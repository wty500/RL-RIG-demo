"""
RL-RIG reward function module.

Reward functions are passed to `GRPOTrainer` as callables and invoked during training.

GPU allocation (optimized layout):
- GPU 0: vLLM Judger service (standalone process accessed through HTTP)
- GPU 1-4: Actor VLM (4-way Data Parallel + DeepSpeed ZeRO-3)
- GPU 5-6: Image Editor x2 (parallel inference)
- GPU 7: idle (available for other work)

Optimization notes:
- The Judger runs as an independent vLLM service and is called over HTTP.
- `max_tokens=16384` supports long outputs.
- Score extraction retries automatically and returns `0` if all retries fail.
"""

import os
import re
import torch
import base64
import requests
from io import BytesIO
from PIL import Image
from typing import List, Optional, Callable
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

# Global singletons initialized before training starts.
_image_editors = []  # Support multiple editors.
_image_editor_devices = []  # GPU assigned to each editor.

# vLLM Judger service configuration.
_vllm_api_url = None  # vLLM API URL (e.g., "http://localhost:8100")
_vllm_processor = None  # Processor used to prepare image inputs.
_judger_device = None  # Judger GPU (transformers mode only).
_vllm_model_name = os.environ.get("RL_RIG_JUDGER_VLLM_MODEL_NAME", "Qwen3-VL-8B-Thinking")

# Backward compatibility with the old transformers-based path.
_judgers = []  # Support multiple judgers (legacy mode).
_judger_processors = []
_judger_devices = []

# Thread locks to keep CUDA calls safe.
_editor_locks = []
_judger_lock = threading.Lock()  # Judger lock.

# Backward-compatible single-model handles.
_judger_model = None
_judger_processor = None

# Whether to use the vLLM API.
_use_vllm_api = False


def get_image_editors():
    """Return the list of Image Editors."""
    global _image_editors
    if not _image_editors:
        raise RuntimeError("Image Editors not initialized. Call init_reward_models() first.")
    return _image_editors


def get_judger(idx: int = 0):
    """Return a Judger instance."""
    global _judgers, _judger_processors, _judger_model, _judger_processor
    # Backward compatibility for the old single-Judger mode.
    if _judgers:
        if idx >= len(_judgers):
            idx = idx % len(_judgers)
        return _judgers[idx], _judger_processors[idx]
    elif _judger_model is not None:
        return _judger_model, _judger_processor
    else:
        raise RuntimeError("Judger not initialized. Call init_reward_models() first.")


def init_reward_models(
    image_editor_path: str,
    judger_path: str,
    image_editor_devices: List[int] = [5, 6],  # List of editor GPUs.
    judger_device: int = 7,  # Judger GPU (transformers mode only).
    dtype: torch.dtype = torch.bfloat16,
    use_vllm_api: bool = True,  # Whether to use the vLLM API service.
    vllm_api_url: str = "http://localhost:8100",  # vLLM API URL
):
    """
    Initialize the models required for reward computation.

    Optimized layout (vLLM API mode):
    - GPU 0: vLLM Judger service (standalone process, must be started beforehand)
    - GPU 1-4: Actor VLM (4-way Data Parallel + DeepSpeed ZeRO-3)
    - GPU 5-6: Image Editor x2 (parallel inference)
    - GPU 7: idle

    Args:
        image_editor_path: path to the Qwen-Image-Edit model
        judger_path: path to the Judger VLM
        image_editor_devices: GPUs used by the Image Editors (default: `[5, 6]`)
        judger_device: GPU used by the Judger (transformers mode only)
        dtype: model precision
        use_vllm_api: whether to use the vLLM API service (default: `True`)
        vllm_api_url: vLLM API endpoint (default: `http://localhost:8100`)
    """
    global _image_editors, _image_editor_devices, _judger_model, _judger_processor, _editor_locks
    global _judgers, _judger_processors, _judger_devices
    global _vllm_api_url, _vllm_processor, _judger_device, _use_vllm_api, _vllm_model_name

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _use_vllm_api = use_vllm_api
    _vllm_api_url = vllm_api_url
    _judger_device = judger_device
    _vllm_model_name = os.environ.get("RL_RIG_JUDGER_VLLM_MODEL_NAME", "Qwen3-VL-8B-Thinking")

    # Only rank 0 loads the heavy reward models.
    if local_rank == 0:
        from diffusers import QwenImageEditPipeline

        # Load multiple Image Editors.
        _image_editors = []
        _image_editor_devices = image_editor_devices
        _editor_locks = [threading.Lock() for _ in image_editor_devices]

        for i, device_id in enumerate(image_editor_devices):
            print(f"[RewardModels] Rank 0: Loading Image Editor {i} on GPU {device_id}...")

            editor = QwenImageEditPipeline.from_pretrained(
                image_editor_path,
                torch_dtype=dtype,
            )
            editor = editor.to(f"cuda:{device_id}")
            editor.set_progress_bar_config(disable=True)
            _image_editors.append(editor)

            print(f"[RewardModels] Rank 0: Image Editor {i} loaded on GPU {device_id}")

        # Load the Judger.
        if use_vllm_api:
            # Use the vLLM API service, which must be started beforehand.
            print(f"[RewardModels] Rank 0: Using vLLM API at {vllm_api_url}")

            # Probe the API endpoint.
            try:
                response = requests.get(f"{vllm_api_url}/health", timeout=5)
                if response.status_code == 200:
                    print(f"[RewardModels] Rank 0: vLLM API is healthy")
                else:
                    print(f"[RewardModels] Rank 0: vLLM API returned status {response.status_code}")
            except Exception as e:
                print(f"[RewardModels] Rank 0: Warning - vLLM API not reachable: {e}")
                print(f"[RewardModels] Rank 0: Make sure to start vLLM server with: bash start_vllm_judger.sh")

            # Preserve legacy variables for compatibility.
            _judgers = []
            _judger_processors = []
            _judger_devices = []
        else:
            # Load the Judger with transformers for the legacy path.
            from transformers import AutoProcessor, AutoModelForImageTextToText

            print(f"[RewardModels] Rank 0: Loading Judger with transformers on GPU {judger_device}...")

            processor = AutoProcessor.from_pretrained(judger_path, trust_remote_code=True)
            model = AutoModelForImageTextToText.from_pretrained(
                judger_path,
                torch_dtype=dtype,
                device_map={"": f"cuda:{judger_device}"},
                trust_remote_code=True,
            )
            model.eval()

            _judgers = [model]
            _judger_processors = [processor]
            _judger_devices = [judger_device]
            _judger_model = model
            _judger_processor = processor

            print(f"[RewardModels] Rank 0: Transformers Judger loaded on GPU {judger_device}")

        print(f"[RewardModels] Rank 0: All models loaded! {len(_image_editors)} Editors, vLLM_API={use_vllm_api}")

        # Initialize the asynchronous pipeline for true generate-edit overlap.
        try:
            from async_reward import init_async_pipeline
            init_async_pipeline(
                image_editors=_image_editors,
                editor_devices=_image_editor_devices,
                judger_model=_judgers[0] if _judgers else None,
                judger_processor=_judger_processors[0] if _judger_processors else None,
                num_inference_steps=20,  # Fewer steps for faster reward-side inference.
            )
            print(f"[RewardModels] Rank 0: Async pipeline initialized")
        except Exception as e:
            print(f"[RewardModels] Rank 0: Async pipeline init failed (non-critical): {e}")
    else:
        # Non-zero ranks keep empty placeholders and receive results through synchronization.
        _image_editors = []
        _judgers = []
        _judger_processors = []
        _judger_model = None
        _judger_processor = None
        print(f"[RewardModels] Rank {local_rank}: Waiting for rank 0 to load models...")

    # Synchronize all processes before training continues.
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        print(f"[RewardModels] Rank {local_rank}: Barrier passed, models ready")


def edit_image_with_editor(
    editor_idx: int,
    image: Image.Image,
    edit_prompt: str,
    num_inference_steps: int = 20  # Lower default step count for speed.
) -> Image.Image:
    """
    Edit an image with the specified Image Editor.

    Args:
        editor_idx: editor index (`0`, `1`, `2`, ...)
        image: input image
        edit_prompt: edit instruction
        num_inference_steps: number of inference steps

    Returns:
        Edited image.
    """
    global _image_editors, _image_editor_devices, _editor_locks

    if editor_idx >= len(_image_editors):
        raise ValueError(f"Editor index {editor_idx} out of range (have {len(_image_editors)} editors)")

    pipe = _image_editors[editor_idx]
    device = f"cuda:{_image_editor_devices[editor_idx]}"

    # Ensure the image is RGB.
    image = image.convert("RGB")

    # Lock each editor so it is not called concurrently.
    with _editor_locks[editor_idx]:
        with torch.inference_mode():
            output = pipe(
                image=image,
                prompt=edit_prompt,
                generator=torch.Generator(device=device).manual_seed(42),
                true_cfg_scale=4.0,
                negative_prompt=" ",
                num_inference_steps=num_inference_steps,
                guidance_scale=1.0,
                num_images_per_prompt=1,
            )
            edited_image = output.images[0]

    return edited_image


def edit_images_parallel(
    images: List[Image.Image],
    edit_prompts: List[str],
    num_inference_steps: int = 20  # Lower default step count for speed.
) -> List[Image.Image]:
    """
    Edit multiple images in parallel.

    Using three editors in parallel reduces editing time by roughly 60%.

    Args:
        images: list of input images
        edit_prompts: list of edit instructions
        num_inference_steps: number of inference steps

    Returns:
        List of edited images in the same order as the inputs.
    """
    global _image_editors

    n_editors = len(_image_editors)
    n_images = len(images)

    if n_editors == 0:
        raise RuntimeError("No Image Editors available")

    # Keep results in input order.
    results = [None] * n_images

    def process_single(idx: int):
        """Process a single image."""
        import time
        editor_idx = idx % n_editors  # Round-robin assignment across editors.
        gpu_id = _image_editor_devices[editor_idx]
        print(f"[Editor] Image {idx} -> Editor {editor_idx} (GPU {gpu_id}), prompt: {edit_prompts[idx][:50]}...")
        start_time = time.time()
        edited = edit_image_with_editor(
            editor_idx,
            images[idx],
            edit_prompts[idx],
            num_inference_steps
        )
        elapsed = time.time() - start_time
        print(f"[Editor] Image {idx} completed on GPU {gpu_id} in {elapsed:.1f}s")
        return idx, edited

    # Process requests in parallel with a thread pool.
    # CUDA calls release the GIL, so parallelism is still useful here.
    with ThreadPoolExecutor(max_workers=n_editors) as executor:
        futures = [executor.submit(process_single, i) for i in range(n_images)]

        for future in as_completed(futures):
            try:
                idx, edited = future.result()
                results[idx] = edited
            except Exception as e:
                print(f"[Editor] Error in parallel editing: {e}")
                import traceback
                traceback.print_exc()

    # Fall back to the original image if any edit failed.
    for i, result in enumerate(results):
        if result is None:
            print(f"[Editor] Warning: Image {i} failed, using original")
            results[i] = images[i]  # Fall back to the original image on failure.

    return results


def _extract_score_from_response(response_text: str, length: int = 1, max_retries: int = 3) -> float:
    """
    Extract the satisfied-condition count from a Judger response and convert it to a ratio.

    Args:
        response_text: raw response text from the Judger
        length: total number of conditions, used to normalize the score
        max_retries: maximum retry count (logged only; retries happen at the caller)

    Returns:
        Score in `[0.0, 1.0]`; returns `-1.0` when extraction fails and a retry is needed.

    Extraction failure cases:
        - the response is empty
        - no number can be extracted
        - the extracted count is greater than `length`
        - the extracted count is negative
    """
    if not response_text:
        print(f"[ScoreExtract] Failed: empty response")
        return -1.0

    extracted_count = None
    extraction_method = None

    try:
        # Method 1: extract from `\boxed{}` (preferred format).
        if "boxed{" in response_text:
            # Match integers.
            boxed_match = re.findall(r'\\{1,2}boxed\{(\d+)\}', response_text)
            if boxed_match:
                extracted_count = int(boxed_match[-1])  # Use the last match.
                extraction_method = "boxed"

        # Method 2: extract from the `<answer>` tag.
        if extracted_count is None and "<answer>" in response_text and "</answer>" in response_text:
            answer_content = response_text.rsplit("<answer>", 1)[-1].split("</answer>")[0]
            # Match integers.
            numbers = re.findall(r'(\d+)', answer_content)
            if numbers:
                extracted_count = int(numbers[-1])
                extraction_method = "answer_tag"

        # Method 3: look for the last integer as a fallback.
        # Only inspect the last 200 characters to reduce false matches.
        if extracted_count is None:
            tail_text = response_text[-200:] if len(response_text) > 200 else response_text
            # Match integers.
            numbers = re.findall(r'\b(\d+)\b', tail_text)
            if numbers:
                # Filter out obviously invalid counts.
                valid_numbers = [int(n) for n in numbers if int(n) <= length]
                if valid_numbers:
                    extracted_count = valid_numbers[-1]
                    extraction_method = "tail_integer"

        # Validate the extracted count.
        if extracted_count is None:
            print(f"[ScoreExtract] Failed: no count extracted from response")
            return -1.0

        # Check whether the count is in the valid range `[0, length]`.
        if extracted_count < 0:
            print(f"[ScoreExtract] Failed: extracted count {extracted_count} < 0 (method: {extraction_method})")
            return -1.0

        if extracted_count > length:
            print(f"[ScoreExtract] Failed: extracted count {extracted_count} > {length} (method: {extraction_method})")
            return -1.0

        # Convert the count to a normalized score.
        score = extracted_count / max(1, length)
        print(f"[ScoreExtract] Success: count={extracted_count}/{length}, score={score:.4f} (method: {extraction_method})")
        return score

    except Exception as e:
        print(f"[ScoreExtract] Error: {e}")
        return -1.0


def judge_images_batch_vllm(
    edited_images: List[Image.Image],
    original_prompts: List[str],
    max_retries: int = 3,
    max_tokens: int = 16384,
    ) -> List[float]:
    """
    Evaluate multiple images in batch with vLLM (high-throughput parallel inference).

    Args:
        edited_images: list of edited images
        original_prompts: list of original description prompts
        max_retries: maximum retry count when score extraction fails
        max_tokens: maximum number of generated tokens

    Returns:
        List of scores in `[0.0, 1.0]`.
    """
    global _vllm_judger, _vllm_processor, _judger_lock

    if _vllm_judger is None:
        raise RuntimeError("vLLM Judger not initialized. Call init_reward_models() first.")

    n_images = len(edited_images)
    if n_images == 0:
        return []

    from vllm import SamplingParams

    # Prepare all requests.
    all_prompts = []
    all_images = []
    all_lengths = []  # Number of conditions for each image.

    for i, (image, orig_prompt) in enumerate(zip(edited_images, original_prompts)):
        image = image.convert("RGB")

        # Parse the prompt into individual description clauses.
        prompt_parts = orig_prompt.split('; ')
        prompt_parts = [p.strip() for p in prompt_parts if p.strip()]
        if prompt_parts and prompt_parts[-1].lower() in ['description', 'desc']:
            prompt_parts = prompt_parts[:-1]

        length = len(prompt_parts)
        all_lengths.append(length)

        if length == 0:
            all_prompts.append(None)
            all_images.append(None)
            continue

        new_prompt = '; '.join(prompt_parts)

        # Ask the Judger for the integer count of satisfied conditions.
        query = f"""How many of the following {length} descriptions does this image satisfy?
-----
{new_prompt}
-----
Please analyze step by step, and finally give the NUMBER of satisfied descriptions (an integer from 0 to {length}) in \\boxed{{}} format.

Example output format: \\boxed{{4}}"""

        # Build the multimodal request payload.
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": query},
            ],
        }]

        # Build the final prompt with the processor.
        try:
            text_prompt = _vllm_processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            all_prompts.append(text_prompt)
            all_images.append(image)
        except Exception as e:
            print(f"[vLLM Judger] Error preparing prompt {i}: {e}")
            all_prompts.append(None)
            all_images.append(None)

    # Initialize results.
    scores = [0.0] * n_images
    pending_indices = [i for i in range(n_images) if all_prompts[i] is not None]

    # Sampling parameters.
    sampling_params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        max_tokens=max_tokens,
    )

    # Retry loop.
    for retry in range(max_retries):
        if not pending_indices:
            break

        # Prepare the current batch.
        batch_prompts = [all_prompts[i] for i in pending_indices]

        print(f"[vLLM Judger] Retry {retry + 1}/{max_retries}: Processing {len(pending_indices)} images...")

        try:
            with _judger_lock:
                # Run batched vLLM inference.
                # VLM support in vLLM may require special handling.
                outputs = _vllm_judger.generate(
                    prompts=batch_prompts,
                    sampling_params=sampling_params,
                    # For VLMs, image payloads may need to be passed explicitly.
                    # multi_modal_data=[{"image": img} for img in batch_images],
                )

            # Process outputs.
            still_pending = []
            for j, (idx, output) in enumerate(zip(pending_indices, outputs)):
                response_text = output.outputs[0].text
                length = all_lengths[idx]
                score = _extract_score_from_response(response_text, length)

                if score >= 0:
                    scores[idx] = score
                    print(f"[vLLM Judger] Image {idx}: score={score:.4f}")
                else:
                    # Extraction failed and will be retried.
                    still_pending.append(idx)
                    print(f"[vLLM Judger] Image {idx}: extraction failed, will retry")
                    print(f"  Response (last 200 chars): {response_text[-200:]}")

            pending_indices = still_pending

        except Exception as e:
            print(f"[vLLM Judger] Batch inference error: {e}")
            import traceback
            traceback.print_exc()
            # On batch failure, all pending samples fall back to zero.
            break

    # Any samples that still fail after all retries receive zero.
    for idx in pending_indices:
        print(f"[vLLM Judger] Image {idx}: all retries failed, returning 0")
        scores[idx] = 0.0

    return scores


def judge_image_with_judger(judger_idx: int, edited_image: Image.Image, original_prompt: str, max_retries: int = 3) -> float:
    """
    Evaluate an edited image with the specified Judger VLM, with retry logic.

    Args:
        judger_idx: judger index
        edited_image: edited image
        original_prompt: original description prompt
        max_retries: maximum retry count when score extraction fails

    Returns:
        Score in `[0.0, 1.0]`; returns `0.0` if extraction ultimately fails.
    """
    global _judgers, _judger_processors, _judger_model, _judger_processor, _use_vllm
    global _vllm_judger, _vllm_processor, _judger_lock

    image = edited_image.convert("RGB")

    # Parse the prompt into description clauses.
    prompt_parts = original_prompt.split('; ')
    prompt_parts = [p.strip() for p in prompt_parts if p.strip()]
    if prompt_parts and prompt_parts[-1].lower() in ['description', 'desc']:
        prompt_parts = prompt_parts[:-1]

    length = len(prompt_parts)
    if length == 0:
        return 0.0

    new_prompt = '; '.join(prompt_parts)

    # Ask the Judger for the integer count of satisfied conditions.
    query = f"""How many of the following {length} descriptions does this image satisfy?
-----
{new_prompt}
-----
Please analyze step by step, and finally give the NUMBER of satisfied descriptions (an integer from 0 to {length}) in \\boxed{{}} format.

Example output format: \\boxed{{4}}"""

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": query},
        ],
    }]

    # Dispatch through either the vLLM API or local transformers inference.
    if _use_vllm_api:
        return _judge_single_vllm_api(image, query, length, max_retries)
    else:
        return _judge_single_transformers(judger_idx, messages, length, max_retries)


def _judge_single_vllm_api(image: Image.Image, query: str, length: int, max_retries: int = 3) -> float:
    """Evaluate a single image through the vLLM API, with retries.

    Args:
        image: image input
        query: query text
        length: total number of conditions
        max_retries: maximum retry count

    Note: no lock is used here; the vLLM service handles concurrency on its own.
    """
    global _vllm_api_url, _vllm_model_name

    # Convert the image to base64.
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

    # Build an OpenAI-compatible request payload.
    payload = {
        "model": _vllm_model_name,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{img_base64}"
                        }
                    },
                    {
                        "type": "text",
                        "text": query
                    }
                ]
            }
        ],
        "max_tokens": 8192,
        "temperature": 0.6,
        "top_p": 0.95,
    }

    for retry in range(max_retries):
        try:
            # Do not lock here; let the vLLM service handle concurrency.
            response = requests.post(
                f"{_vllm_api_url}/v1/chat/completions",
                json=payload,
                timeout=1200,  # 20-minute timeout.
            )

            if response.status_code != 200:
                print(f"[vLLM API] Retry {retry + 1}/{max_retries}: HTTP {response.status_code}")
                print(f"  Response: {response.text[:500]}")
                continue

            result = response.json()
            response_text = result["choices"][0]["message"]["content"]
            score = _extract_score_from_response(response_text, length)

            if score >= 0:
                print(f"[vLLM API] Success: score={score:.4f}")
                print(f"  Response: {response_text}")
                return score
            else:
                print(f"[vLLM API] Retry {retry + 1}/{max_retries}: extraction failed")
                print(f"  Response: {response_text}")

        except requests.exceptions.Timeout:
            print(f"[vLLM API] Retry {retry + 1}/{max_retries}: timeout")
        except Exception as e:
            print(f"[vLLM API] Retry {retry + 1}/{max_retries} error: {e}")

    print(f"[vLLM API] All {max_retries} retries failed, returning 0")
    return 0.0


def _judge_single_transformers(judger_idx: int, messages: List, length: int, max_retries: int = 3) -> float:
    """Evaluate a single image with transformers, with retries."""
    global _judgers, _judger_processors, _judger_model, _judger_processor

    # Pick the matching Judger instance.
    if _judgers and judger_idx < len(_judgers):
        model = _judgers[judger_idx]
        processor = _judger_processors[judger_idx]
    else:
        model, processor = get_judger(0)

    for retry in range(max_retries):
        try:
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )

            device = next(model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=16384,  # Increased to 16384.
                    temperature=0.6,
                    top_p=0.95,
                    do_sample=True,
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs['input_ids'], generated_ids)
            ]

            response_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )[0]

            score = _extract_score_from_response(response_text, length)

            if score >= 0:
                return score
            else:
                print(f"[Judger {judger_idx}] Retry {retry + 1}/{max_retries}: extraction failed")
                print(f"  Response (last 200 chars): {response_text[-200:]}")

        except Exception as e:
            print(f"[Judger {judger_idx}] Retry {retry + 1}/{max_retries} error: {e}")

    print(f"[Judger {judger_idx}] All {max_retries} retries failed, returning 0")
    return 0.0


def judge_image(edited_image: Image.Image, original_prompt: str, max_retries: int = 3) -> float:
    """
    Evaluate an edited image with the Judger VLM, with retry logic.

    Args:
        edited_image: edited image
        original_prompt: original description prompt
        max_retries: maximum retry count when score extraction fails

    Returns:
        Score in `[0.0, 1.0]`; returns `0.0` if extraction ultimately fails.
    """
    # Call `judge_image_with_judger` directly with the default `judger_idx=0`.
    return judge_image_with_judger(0, edited_image, original_prompt, max_retries)


def parse_edit_instruction(completion: str) -> str:
    """
    Parse an edit instruction from the Actor output.

    Supported formats, in priority order:
    1. `\\boxed{edit instruction}`: preferred, because it cleanly separates reasoning from the final answer
    2. `<answer>edit instruction</answer>`
    3. raw text with the reasoning section stripped out

    Args:
        completion: text generated by the Actor

    Returns:
        Parsed edit instruction.
    """
    # First try to extract from `\boxed{}` (preferred format).
    # Nested braces are supported.
    boxed_match = re.findall(r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', completion, re.DOTALL)
    if not boxed_match:
        # Also handle `\\boxed`, which some models emit with a doubled backslash.
        boxed_match = re.findall(r'\\\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', completion, re.DOTALL)
    if boxed_match:
        return boxed_match[-1].strip()

    # Try extracting from the `<answer>` tag.
    answer_match = re.findall(r'<answer>(.*?)</answer>', completion, re.DOTALL)
    if answer_match:
        return answer_match[-1].strip()

    # Otherwise return a cleaned version of the raw text.
    # Remove the `<think>...</think>` section.
    cleaned = re.sub(r'<think>.*?</think>', '', completion, flags=re.DOTALL)
    return cleaned.strip()[:500]  # Cap the length to avoid overly long inputs.


def image_edit_reward(prompts: List, completions: List, **kwargs) -> List[float]:
    """
    RL-RIG image-edit reward function.

    Flow:
    1. parse edit instructions from Actor completions
    2. run three Image Editors in parallel
    3. score the results with the Judger VLM
    4. return the reward list

    Distributed strategy:
    1. gather data from all processes to rank 0
    2. let rank 0 compute rewards with parallel Editors
    3. broadcast results back to all processes

    Args:
        prompts: original prompt list for the current process
        completions: Actor completion list for the current process
        **kwargs: includes `image_path`, `original_prompt`, and related fields

    Returns:
        Reward scores for the current process slice.
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    # Get image paths and original descriptions.
    image_paths = kwargs.get('image_path', [])
    original_prompts = kwargs.get('original_prompt', kwargs.get('solution', prompts))

    # Normalize list lengths.
    if image_paths and isinstance(image_paths[0], list):
        # For multi-image inputs, use the first image.
        image_paths = [p[0] for p in image_paths]

    n_local_samples = len(completions)

    # Non-distributed mode or single-process training.
    if not torch.distributed.is_initialized() or world_size == 1:
        return _compute_rewards_parallel(
            completions, image_paths, original_prompts, prompts, local_rank
        )

    # Distributed mode: synchronize data across processes.
    local_data = {
        'completions': completions,
        'image_paths': image_paths,
        'original_prompts': original_prompts if isinstance(original_prompts, list) else [original_prompts] * n_local_samples,
        'prompts': prompts,
    }

    # Gather data from all processes.
    gathered_data = [None] * world_size
    torch.distributed.all_gather_object(gathered_data, local_data)

    # Merge all gathered data.
    all_completions = []
    all_image_paths = []
    all_original_prompts = []
    all_prompts = []
    samples_per_rank = []

    for data in gathered_data:
        n = len(data['completions'])
        samples_per_rank.append(n)
        all_completions.extend(data['completions'])
        all_image_paths.extend(data['image_paths'])
        all_original_prompts.extend(data['original_prompts'])
        all_prompts.extend(data['prompts'])

    total_samples = sum(samples_per_rank)

    # Rank 0 computes all rewards with parallel Editors.
    if local_rank == 0:
        all_rewards = _compute_rewards_parallel(
            all_completions, all_image_paths, all_original_prompts, all_prompts, local_rank
        )
        all_rewards_tensor = torch.tensor(all_rewards, dtype=torch.float32, device=f"cuda:{local_rank}")
    else:
        all_rewards_tensor = torch.zeros(total_samples, dtype=torch.float32, device=f"cuda:{local_rank}")

    # Broadcast all rewards.
    torch.distributed.broadcast(all_rewards_tensor, src=0)

    # Slice out the rewards for the current process.
    start_idx = sum(samples_per_rank[:local_rank])
    end_idx = start_idx + samples_per_rank[local_rank]
    local_rewards = all_rewards_tensor[start_idx:end_idx].tolist()

    return local_rewards


def _compute_rewards_parallel(
    completions: List,
    image_paths: List,
    original_prompts: List,
    prompts: List,
    local_rank: int,
) -> List[float]:
    """
    Compute rewards in parallel using multiple Editors.

    Args:
        completions: all completions
        image_paths: all image paths
        original_prompts: all original descriptions
        prompts: all prompts
        local_rank: current process rank

    Returns:
        Reward list.
    """
    n_samples = len(completions)
    
    # Step 1: parse all edit instructions.
    edit_instructions = []
    images = []
    valid_indices = []  # Track indices of valid samples.

    print(f"\n{'='*60}")
    print(f"[VLM Output] Processing {n_samples} completions:")
    print(f"{'='*60}")
    
    for i, completion in enumerate(completions):
        try:
            # Parse the edit instruction.
            if isinstance(completion, list):
                raw_content = completion[0].get('content', '')
                edit_instruction = parse_edit_instruction(raw_content)
            else:
                raw_content = completion
                edit_instruction = parse_edit_instruction(completion)

            # Log the raw VLM output.
            print(f"\n[VLM Output #{i}]")
            print(f"  Raw output (first 300 chars): {raw_content[:300]}...")
            print(f"  Parsed edit instruction: {edit_instruction[:100]}..." if len(edit_instruction) > 100 else f"  Parsed edit instruction: {edit_instruction}")

            # Load the original image.
            if i < len(image_paths):
                image_path = image_paths[i]
                if isinstance(image_path, str):
                    image = Image.open(image_path).convert("RGB")
                    print(f"  Image path: {image_path}")
                else:
                    image = image_path  # Already a PIL Image.
                    print(f"  Image: PIL Image object")
            else:
                print(f"[Reward] Warning: No image for index {i}")
                continue

            edit_instructions.append(edit_instruction)
            images.append(image)
            valid_indices.append(i)

        except Exception as e:
            print(f"[Reward] Error loading sample {i}: {e}")
    
    print(f"{'='*60}\n")

    # Steps 2 and 3: parallel editing + scoring.
    rewards = [0.0] * n_samples  # Default to zero.

    if images:
        n_editors = len(_image_editors)
        n_judgers = len(_judgers) if _judgers else 1

        print(f"[Reward] Processing {len(images)} images with {n_editors} Editors + {n_judgers} Judgers...")
        start_time = datetime.now()

        # Deduplicate identical `(image, edit_prompt)` pairs so they are executed only once.
        # `key = (image_id, edit_prompt)`, `value = list[indices]`
        from collections import defaultdict
        import hashlib

        def get_image_hash(img):
            """Compute a lightweight image hash."""
            img_small = img.resize((64, 64))
            return hashlib.md5(img_small.tobytes()).hexdigest()

        # Build the deduplication map.
        dedup_map = defaultdict(list)  # `(image_hash, edit_prompt) -> [indices]`
        for idx in range(len(images)):
            img_hash = get_image_hash(images[idx])
            edit_prompt = edit_instructions[idx][:200]  # Truncated prompt.
            key = (img_hash, edit_prompt)
            dedup_map[key].append(idx)

        unique_tasks = list(dedup_map.keys())
        print(f"[Reward] Dedup: {len(images)} tasks -> {len(unique_tasks)} unique (saved {len(images) - len(unique_tasks)} duplicates)")

        # Store results for unique tasks only.
        unique_results = {}  # key -> (edited_image, score)

        def process_unique_task(task_key):
            """Process one unique edit task."""
            img_hash, edit_prompt = task_key
            # Use the first index as the representative sample.
            idx = dedup_map[task_key][0]
            editor_idx = idx % n_editors
            judger_idx = idx % n_judgers

            image = images[idx]
            valid_idx = valid_indices[idx]

            # Get the original description.
            if valid_idx < len(original_prompts):
                orig_prompt = original_prompts[valid_idx]
            else:
                orig_prompt = prompts[valid_idx] if valid_idx < len(prompts) else ""

            try:
                # Step 1: edit the image.
                with _editor_locks[editor_idx]:
                    editor = _image_editors[editor_idx]

                    edit_start = datetime.now()
                    edited = editor(
                        image=image,
                        prompt=edit_prompt,
                        num_inference_steps=20,
                        guidance_scale=1.0,
                    ).images[0]
                    edit_time = (datetime.now() - edit_start).total_seconds()

                # Step 2: score it. No lock is used here; let vLLM handle concurrency.
                judge_start = datetime.now()
                score = judge_image_with_judger(judger_idx, edited, orig_prompt)
                judge_time = (datetime.now() - judge_start).total_seconds()

                n_duplicates = len(dedup_map[task_key])
                print(f"[Worker] Task done: Editor {editor_idx} ({edit_time:.1f}s) + Judger ({judge_time:.1f}s) = {score:.2f} (applies to {n_duplicates} samples)")
                return task_key, score

            except Exception as e:
                print(f"[Worker] Error processing task: {e}")
                import traceback
                traceback.print_exc()
                return task_key, 0.0

        # Execute unique tasks in parallel.
        with ThreadPoolExecutor(max_workers=max(n_editors, n_judgers)) as executor:
            futures = [executor.submit(process_unique_task, key) for key in unique_tasks]

            for future in as_completed(futures):
                try:
                    task_key, score = future.result()
                    unique_results[task_key] = score
                except Exception as e:
                    print(f"[Reward] Error in parallel processing: {e}")

        # Map unique-task scores back to all original samples.
        for task_key, indices in dedup_map.items():
            score = unique_results.get(task_key, 0.0)
            for idx in indices:
                valid_idx = valid_indices[idx]
                rewards[valid_idx] = score

        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"[Reward] All processing completed in {elapsed:.1f}s ({elapsed/len(unique_tasks):.1f}s per unique task)")

    # Debug logging
    if local_rank == 0 and os.getenv("DEBUG_MODE") == "true":
        log_path = os.getenv("LOG_PATH", "/tmp/rl_rig_reward.log")
        current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
        with open(log_path, "a", encoding='utf-8') as f:
            f.write(f"------------- {current_time} Image Edit Rewards (Parallel) -------------\n")
            f.write(f"Editors: {len(_image_editors)}, Samples: {n_samples}\n")
            for i, reward in enumerate(rewards):
                f.write(f"[{i}] Reward: {reward:.4f}\n")

    return rewards


def format_reward(prompts: List, completions: List, **kwargs) -> List[float]:
    """
    Format reward function: check whether the output contains a `\\boxed{}` edit instruction.

    Args:
        prompts: original prompt list (unused, but required by the `VLMGRPOTrainer` signature)
        completions: Actor-generated completion list

    Returns:
        Format reward list (`1.0` if the format matches, `0.0` otherwise).
    """
    # Match the `\boxed{...}` format, supporting both `\boxed` and `\\boxed`.
    pattern = r"\\{1,2}boxed\{.+?\}"

    rewards = []
    for completion in completions:
        if isinstance(completion, list):
            content = completion[0].get('content', '')
        else:
            content = completion

        match = re.search(pattern, content, re.DOTALL)
        rewards.append(1.0 if match else 0.0)

    return rewards


# Asynchronous version of `image_edit_reward` with true pipeline overlap.
def image_edit_reward_async(prompts: List, completions: List, **kwargs) -> List[float]:
    """
    Asynchronous-pipeline image-edit reward function.

    Uses `AsyncPipelineRewardCalculator` to overlap VLM generation and Editor inference for real.
    """
    from async_reward import async_image_edit_reward
    return async_image_edit_reward(prompts, completions, **kwargs)


# Reward function registry.
REWARD_FUNCS_REGISTRY = {
    "image_edit": image_edit_reward,      # Parallel Editors, but waits for VLM generation to finish.
    "image_edit_async": image_edit_reward_async,  # True asynchronous pipeline.
    "format": format_reward,
}


def get_reward_func(name: str) -> Callable:
    """Return a reward function by name."""
    if name not in REWARD_FUNCS_REGISTRY:
        raise ValueError(f"Unknown reward function: {name}. Available: {list(REWARD_FUNCS_REGISTRY.keys())}")
    return REWARD_FUNCS_REGISTRY[name]

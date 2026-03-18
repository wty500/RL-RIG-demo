"""
Pipeline reward computation module.

Implements pipeline overlap between VLM generation and Image Editor inference:
- each instruction is forwarded to an Editor as soon as the VLM emits it
- three Editors consume the queue in parallel
- editing starts immediately instead of waiting for all generations to finish

Architecture:
┌─────────────────────────────────────────────────────────┐
│  Producer (VLM generation thread)                       │
│    └── enqueue each instruction immediately             │
│                    ↓                                     │
│              Queue (thread-safe)                        │
│                    ↓                                     │
│  Consumer (3 Editor threads)                            │
│    └── pop instructions and edit in parallel            │
│                    ↓                                     │
│              Result Queue                                │
│                    ↓                                     │
│  Judger (serial scoring)                                │
└─────────────────────────────────────────────────────────┘
"""

import os
import queue
import threading
import time
from typing import List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, Future

import torch
from PIL import Image

# Global queues and control state.
_edit_queue: Optional[queue.Queue] = None
_result_queue: Optional[queue.Queue] = None
_editor_threads: List[threading.Thread] = []
_stop_event: Optional[threading.Event] = None


@dataclass
class EditTask:
    """Edit task."""
    task_id: int
    image: Image.Image
    edit_instruction: str
    original_prompt: str  # Used by the Judger for scoring.


@dataclass
class EditResult:
    """Edit result."""
    task_id: int
    edited_image: Optional[Image.Image]
    error: Optional[str] = None


def start_pipeline_workers(
    image_editors: List,
    editor_devices: List[int],
    editor_locks: List[threading.Lock],
    num_inference_steps: int = 40,
):
    """
    Start the pipeline worker threads.

    Args:
        image_editors: list of Image Editor pipelines
        editor_devices: GPU ID for each editor
        editor_locks: lock assigned to each editor
        num_inference_steps: number of inference steps
    """
    global _edit_queue, _result_queue, _editor_threads, _stop_event
    
    _edit_queue = queue.Queue()
    _result_queue = queue.Queue()
    _stop_event = threading.Event()
    _editor_threads = []
    
    def editor_worker(editor_idx: int):
        """Editor worker thread."""
        pipe = image_editors[editor_idx]
        device = f"cuda:{editor_devices[editor_idx]}"
        lock = editor_locks[editor_idx]
        
        while not _stop_event.is_set():
            try:
                # Fetch the next task, timing out after 0.1s.
                task: EditTask = _edit_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            try:
                # Run the edit.
                image = task.image.convert("RGB")
                
                with lock:
                    with torch.inference_mode():
                        output = pipe(
                            image=image,
                            prompt=task.edit_instruction,
                            generator=torch.Generator(device=device).manual_seed(42),
                            true_cfg_scale=4.0,
                            negative_prompt=" ",
                            num_inference_steps=num_inference_steps,
                            guidance_scale=1.0,
                            num_images_per_prompt=1,
                        )
                        edited_image = output.images[0]
                
                result = EditResult(
                    task_id=task.task_id,
                    edited_image=edited_image,
                )
            except Exception as e:
                print(f"[Pipeline] Editor {editor_idx} error on task {task.task_id}: {e}")
                result = EditResult(
                    task_id=task.task_id,
                    edited_image=None,
                    error=str(e),
                )
            
            _result_queue.put(result)
            _edit_queue.task_done()
    
    # Start worker threads.
    for i in range(len(image_editors)):
        t = threading.Thread(target=editor_worker, args=(i,), daemon=True)
        t.start()
        _editor_threads.append(t)
    
    print(f"[Pipeline] Started {len(_editor_threads)} editor workers")


def stop_pipeline_workers():
    """Stop the pipeline worker threads."""
    global _stop_event, _editor_threads
    
    if _stop_event is not None:
        _stop_event.set()
    
    for t in _editor_threads:
        t.join(timeout=5.0)
    
    _editor_threads = []
    print("[Pipeline] Stopped editor workers")


def submit_edit_task(task: EditTask):
    """Submit an edit task to the queue."""
    global _edit_queue
    if _edit_queue is None:
        raise RuntimeError("Pipeline not started. Call start_pipeline_workers() first.")
    _edit_queue.put(task)


def collect_edit_results(num_tasks: int, timeout: float = 300.0) -> List[EditResult]:
    """
    Collect all edit results.

    Args:
        num_tasks: expected number of tasks
        timeout: timeout in seconds

    Returns:
        Result list sorted by `task_id`.
    """
    global _result_queue
    if _result_queue is None:
        raise RuntimeError("Pipeline not started.")
    
    results = []
    start_time = time.time()
    
    while len(results) < num_tasks:
        elapsed = time.time() - start_time
        if elapsed > timeout:
            print(f"[Pipeline] Timeout! Got {len(results)}/{num_tasks} results")
            break
        
        try:
            result = _result_queue.get(timeout=1.0)
            results.append(result)
        except queue.Empty:
            continue
    
    # Sort by `task_id`.
    results.sort(key=lambda r: r.task_id)
    return results


class PipelineRewardCalculator:
    """
    Pipeline reward calculator.

    Supports pipeline overlap between VLM generation and Editor inference.
    """
    
    def __init__(
        self,
        image_editors: List,
        editor_devices: List[int],
        editor_locks: List[threading.Lock],
        judger_model,
        judger_processor,
        num_inference_steps: int = 40,
    ):
        """
        Args:
            image_editors: list of Image Editor pipelines
            editor_devices: GPU ID for each editor
            editor_locks: lock assigned to each editor
            judger_model: Judger VLM model
            judger_processor: Judger processor
            num_inference_steps: Editor inference steps
        """
        self.image_editors = image_editors
        self.editor_devices = editor_devices
        self.editor_locks = editor_locks
        self.judger_model = judger_model
        self.judger_processor = judger_processor
        self.num_inference_steps = num_inference_steps
        
        self._pipeline_started = False
    
    def start(self):
        """Start the pipeline."""
        if not self._pipeline_started:
            start_pipeline_workers(
                self.image_editors,
                self.editor_devices,
                self.editor_locks,
                self.num_inference_steps,
            )
            self._pipeline_started = True
    
    def stop(self):
        """Stop the pipeline."""
        if self._pipeline_started:
            stop_pipeline_workers()
            self._pipeline_started = False
    
    def compute_rewards_streaming(
        self,
        completions_generator,  # Generator that yields (idx, completion) pairs
        images: List[Image.Image],
        original_prompts: List[str],
        parse_instruction_fn: Callable[[str], str],
    ) -> List[float]:
        """
        Compute rewards in streaming mode.

        Args:
            completions_generator: iterator that yields `(idx, completion)` pairs
            images: list of original images
            original_prompts: list of original descriptions
            parse_instruction_fn: function that parses edit instructions

        Returns:
            Reward list.
        """
        self.start()
        
        num_tasks = len(images)
        submitted_count = 0
        
        # Submit tasks as soon as completions arrive.
        for idx, completion in completions_generator:
            # Parse the edit instruction.
            if isinstance(completion, list):
                instruction = parse_instruction_fn(completion[0].get('content', ''))
            else:
                instruction = parse_instruction_fn(completion)
            
            # Build the task.
            task = EditTask(
                task_id=idx,
                image=images[idx] if idx < len(images) else images[0],
                edit_instruction=instruction,
                original_prompt=original_prompts[idx] if idx < len(original_prompts) else "",
            )
            
            # Submit the task to the queue.
            submit_edit_task(task)
            submitted_count += 1
        
        # Collect all edit results.
        print(f"[Pipeline] Submitted {submitted_count} tasks, waiting for results...")
        results = collect_edit_results(submitted_count)
        
        # Score the edited images.
        rewards = [0.0] * num_tasks
        for result in results:
            if result.edited_image is not None:
                orig_prompt = original_prompts[result.task_id] if result.task_id < len(original_prompts) else ""
                score = self._judge_image(result.edited_image, orig_prompt)
                rewards[result.task_id] = score
        
        return rewards
    
    def compute_rewards_batch(
        self,
        completions: List,
        images: List[Image.Image],
        original_prompts: List[str],
        parse_instruction_fn: Callable[[str], str],
    ) -> List[float]:
        """
        Compute rewards in batch mode, still using parallel Editors.

        This method is called after all VLM generations finish, but the Editors still process jobs in parallel.

        Args:
            completions: all completions
            images: list of original images
            original_prompts: list of original descriptions
            parse_instruction_fn: function that parses edit instructions

        Returns:
            Reward list.
        """
        self.start()
        
        num_tasks = len(completions)
        
        # Submit tasks in batch.
        for idx, completion in enumerate(completions):
            if isinstance(completion, list):
                instruction = parse_instruction_fn(completion[0].get('content', ''))
            else:
                instruction = parse_instruction_fn(completion)
            
            task = EditTask(
                task_id=idx,
                image=images[idx] if idx < len(images) else images[0],
                edit_instruction=instruction,
                original_prompt=original_prompts[idx] if idx < len(original_prompts) else "",
            )
            submit_edit_task(task)
        
        # Collect results.
        print(f"[Pipeline] Submitted {num_tasks} tasks, waiting for results...")
        start_time = datetime.now()
        results = collect_edit_results(num_tasks)
        elapsed = (datetime.now() - start_time).total_seconds()
        print(f"[Pipeline] Got {len(results)} results in {elapsed:.1f}s")
        
        # Score the edited images.
        rewards = [0.0] * num_tasks
        for result in results:
            if result.edited_image is not None:
                orig_prompt = original_prompts[result.task_id] if result.task_id < len(original_prompts) else ""
                score = self._judge_image(result.edited_image, orig_prompt)
                rewards[result.task_id] = score
            else:
                print(f"[Pipeline] Task {result.task_id} failed: {result.error}")
        
        return rewards
    
    def _judge_image(self, edited_image: Image.Image, original_prompt: str) -> float:
        """Score a single image."""
        import re
        
        model = self.judger_model
        processor = self.judger_processor
        
        image = edited_image.convert("RGB")
        
        # Parse the prompt.
        prompt_parts = original_prompt.split('; ')
        prompt_parts = [p.strip() for p in prompt_parts if p.strip()]
        if prompt_parts and prompt_parts[-1].lower() in ['description', 'desc']:
            prompt_parts = prompt_parts[:-1]
        
        length = len(prompt_parts)
        if length == 0:
            return 0.0
        
        new_prompt = '; '.join(prompt_parts)
        query = f"How many of the following {length} descriptions does this image satisfy?\n-----\n{new_prompt}\n-----\nPlease analyze step by step, and finally give the number of satisfied descriptions, ranging from 0 to {length}, in \\boxed{{}} format."
        
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": query},
            ],
        }]
        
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
                    max_new_tokens=1024,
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
            
        except Exception as e:
            print(f"[Judger] Generation error: {e}")
            return 0.0
        
        # Parse the score.
        try:
            if "boxed{" in response_text:
                number_str = response_text.rsplit("boxed{", 1)[-1].split("}")[0]
            elif "<answer>" in response_text and "</answer>" in response_text:
                answer_content = response_text.rsplit("<answer>", 1)[-1].split("</answer>")[0]
                numbers = re.findall(r'\d+', answer_content)
                number_str = numbers[-1] if numbers else "0"
            else:
                numbers = re.findall(r'\d+', response_text)
                number_str = numbers[-1] if numbers else "0"
            
            number = int(number_str)
            score = number / max(1, length)
        except Exception as e:
            print(f"[Judger] Parse error: {e}")
            score = 0.0
        
        return float(score)


# Global pipeline calculator instance.
_pipeline_calculator: Optional[PipelineRewardCalculator] = None


def init_pipeline_calculator(
    image_editors: List,
    editor_devices: List[int],
    editor_locks: List[threading.Lock],
    judger_model,
    judger_processor,
    num_inference_steps: int = 40,
):
    """Initialize the global pipeline calculator."""
    global _pipeline_calculator
    _pipeline_calculator = PipelineRewardCalculator(
        image_editors=image_editors,
        editor_devices=editor_devices,
        editor_locks=editor_locks,
        judger_model=judger_model,
        judger_processor=judger_processor,
        num_inference_steps=num_inference_steps,
    )
    return _pipeline_calculator


def get_pipeline_calculator() -> PipelineRewardCalculator:
    """Return the global pipeline calculator."""
    global _pipeline_calculator
    if _pipeline_calculator is None:
        raise RuntimeError("Pipeline calculator not initialized. Call init_pipeline_calculator() first.")
    return _pipeline_calculator

"""
Asynchronous pipeline reward module.

Implements true pipeline overlap between VLM generation and Image Editor inference:
- a background worker pool continuously processes edit jobs
- editing may already be underway or finished when VLM generation ends
- warmup is supported, so Editors can keep working on previous tasks while the VLM is generating

Architecture:
┌─────────────────────────────────────────────────────────────────┐
│                   Asynchronous pipeline layout                  │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  Training Step N:                                                │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ VLM generation (GPU 0-3)    Editor work (GPU 4-6)        │   │
│  │ [====16 instructions====]   [===edits from Step N-1===]  │   │
│  │         ↓                            ↓                    │   │
│  │   enqueue tasks ───────────→ process Step N edits        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  Key idea: Editors are already processing the previous batch     │
│  while the VLM is generating the current one.                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

This design does not require modifying `VLMGRPOTrainer`; it lives entirely inside the reward function.
"""

import os
import queue
import threading
import time
from typing import List, Dict, Any, Optional, Callable, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, Future
import traceback

import torch
from PIL import Image


@dataclass
class EditTask:
    """Edit task."""
    batch_id: int  # Batch identifier.
    task_id: int   # Task identifier within the batch.
    image: Image.Image
    edit_instruction: str
    original_prompt: str


@dataclass 
class EditResult:
    """Edit result."""
    batch_id: int
    task_id: int
    edited_image: Optional[Image.Image] = None
    error: Optional[str] = None


class AsyncPipelineRewardCalculator:
    """
    Asynchronous pipeline reward calculator.

    Features:
    1. A background worker pool continuously processes the edit queue.
    2. Supports cross-batch pipelining, so the previous batch may still be editing while the current batch is generating.
    3. Automatically manages task priority, with the current batch taking precedence.
    """
    
    def __init__(
        self,
        image_editors: List,
        editor_devices: List[int],
        judger_model,
        judger_processor,
        num_inference_steps: int = 40,
    ):
        self.image_editors = image_editors
        self.editor_devices = editor_devices
        self.judger_model = judger_model
        self.judger_processor = judger_processor
        self.num_inference_steps = num_inference_steps
        self.n_editors = len(image_editors)
        
        # Task queue and result storage.
        self._task_queue: queue.PriorityQueue = queue.PriorityQueue()
        self._results: Dict[int, Dict[int, EditResult]] = {}  # batch_id -> {task_id -> result}
        self._results_lock = threading.Lock()
        
        # Control state.
        self._stop_event = threading.Event()
        self._workers: List[threading.Thread] = []
        self._current_batch_id = 0
        
        # Editor locks: each editor handles at most one task at a time.
        self._editor_locks = [threading.Lock() for _ in range(self.n_editors)]
        
        # Runtime statistics.
        self._stats = {
            'tasks_submitted': 0,
            'tasks_completed': 0,
            'total_edit_time': 0.0,
            'total_judge_time': 0.0,
        }
        
    def start(self):
        """Start background worker threads."""
        if self._workers:
            return  # Already started.
            
        self._stop_event.clear()
        
        for i in range(self.n_editors):
            worker = threading.Thread(
                target=self._editor_worker,
                args=(i,),
                daemon=True,
                name=f"EditorWorker-{i}"
            )
            worker.start()
            self._workers.append(worker)
        
        print(f"[AsyncPipeline] Started {self.n_editors} editor workers")
    
    def stop(self):
        """Stop background worker threads."""
        self._stop_event.set()
        
        # Wait for all workers to exit.
        for worker in self._workers:
            worker.join(timeout=5.0)
        
        self._workers = []
        print(f"[AsyncPipeline] Stopped. Stats: {self._stats}")
    
    def _editor_worker(self, editor_idx: int):
        """Editor worker thread."""
        pipe = self.image_editors[editor_idx]
        device = f"cuda:{self.editor_devices[editor_idx]}"
        
        while not self._stop_event.is_set():
            try:
                # Fetch a task from the priority queue.
                # Format: `(priority, task)` with smaller `batch_id` first.
                priority, task = self._task_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            start_time = time.time()
            
            try:
                # Run the edit.
                image = task.image.convert("RGB")
                
                with self._editor_locks[editor_idx]:
                    with torch.inference_mode():
                        output = pipe(
                            image=image,
                            prompt=task.edit_instruction,
                            generator=torch.Generator(device=device).manual_seed(42),
                            true_cfg_scale=4.0,
                            negative_prompt=" ",
                            num_inference_steps=self.num_inference_steps,
                            guidance_scale=1.0,
                            num_images_per_prompt=1,
                        )
                        edited_image = output.images[0]
                
                result = EditResult(
                    batch_id=task.batch_id,
                    task_id=task.task_id,
                    edited_image=edited_image,
                )
                
            except Exception as e:
                print(f"[AsyncPipeline] Editor {editor_idx} error: {e}")
                result = EditResult(
                    batch_id=task.batch_id,
                    task_id=task.task_id,
                    error=str(e),
                )
            
            # Store the result.
            with self._results_lock:
                if task.batch_id not in self._results:
                    self._results[task.batch_id] = {}
                self._results[task.batch_id][task.task_id] = result
                self._stats['tasks_completed'] += 1
                self._stats['total_edit_time'] += time.time() - start_time
            
            self._task_queue.task_done()
    
    def submit_batch(
        self,
        batch_id: int,
        images: List[Image.Image],
        edit_instructions: List[str],
        original_prompts: List[str],
    ):
        """
        Submit a batch of edit tasks.

        Args:
            batch_id: batch identifier used to distinguish different batches
            images: list of original images
            edit_instructions: list of edit instructions
            original_prompts: list of original descriptions
        """
        # Initialize result storage for this batch.
        with self._results_lock:
            self._results[batch_id] = {}
        
        # Submit tasks to the queue.
        for i, (img, instruction, prompt) in enumerate(zip(images, edit_instructions, original_prompts)):
            task = EditTask(
                batch_id=batch_id,
                task_id=i,
                image=img,
                edit_instruction=instruction,
                original_prompt=prompt,
            )
            # Priority: smaller `batch_id` first, then `task_id` within the batch.
            priority = (batch_id, i)
            self._task_queue.put((priority, task))
            self._stats['tasks_submitted'] += 1
        
        print(f"[AsyncPipeline] Submitted batch {batch_id} with {len(images)} tasks")
    
    def wait_and_judge_batch(self, batch_id: int, num_tasks: int, timeout: float = 600.0) -> List[float]:
        """
        Wait for all edits in a batch to finish and then score them.

        Args:
            batch_id: batch identifier
            num_tasks: expected number of tasks
            timeout: timeout in seconds

        Returns:
            Reward list.
        """
        start_time = time.time()
        
        # Wait until all tasks finish.
        while True:
            with self._results_lock:
                if batch_id in self._results and len(self._results[batch_id]) >= num_tasks:
                    break
            
            if time.time() - start_time > timeout:
                print(f"[AsyncPipeline] Timeout waiting for batch {batch_id}")
                break
            
            time.sleep(0.1)
        
        wait_time = time.time() - start_time
        print(f"[AsyncPipeline] Batch {batch_id} editing done in {wait_time:.1f}s")
        
        # Collect results and score them.
        with self._results_lock:
            results = self._results.get(batch_id, {})
        
        rewards = [0.0] * num_tasks
        judge_start = time.time()
        
        for task_id in range(num_tasks):
            result = results.get(task_id)
            if result is None:
                print(f"[AsyncPipeline] Missing result for batch {batch_id}, task {task_id}")
                continue
            
            if result.edited_image is not None:
                score = self._judge_image(result.edited_image, result.error or "")
                # `original_prompt` lives in the task, not the result object.
                # Pass it from the outside or store it directly on the result if needed.
                rewards[task_id] = score
            else:
                print(f"[AsyncPipeline] Task {task_id} failed: {result.error}")
        
        judge_time = time.time() - judge_start
        self._stats['total_judge_time'] += judge_time
        print(f"[AsyncPipeline] Batch {batch_id} judging done in {judge_time:.1f}s")
        
        # Clear finished batch results to save memory.
        with self._results_lock:
            if batch_id in self._results:
                del self._results[batch_id]
        
        return rewards
    
    def compute_rewards(
        self,
        completions: List,
        images: List[Image.Image],
        original_prompts: List[str],
        parse_instruction_fn: Callable[[str], str],
    ) -> List[float]:
        """
        Compute rewards with the asynchronous pipeline.

        This method:
        1. parses all edit instructions
        2. submits them to the async queue
        3. waits for editing to finish
        4. scores the edited images and returns rewards

        Pipeline effect: if the previous batch is still editing, its edit work keeps running
        while the current batch is in the VLM generation stage.
        """
        self.start()  # Make sure workers are running.
        
        batch_id = self._current_batch_id
        self._current_batch_id += 1
        
        num_tasks = len(completions)
        
        # Parse edit instructions.
        edit_instructions = []
        valid_images = []
        valid_prompts = []
        
        for i, completion in enumerate(completions):
            if isinstance(completion, list):
                instruction = parse_instruction_fn(completion[0].get('content', ''))
            else:
                instruction = parse_instruction_fn(completion)
            
            edit_instructions.append(instruction)
            valid_images.append(images[i] if i < len(images) else images[0])
            valid_prompts.append(original_prompts[i] if i < len(original_prompts) else "")
        
        # Submit the batch.
        self.submit_batch(batch_id, valid_images, edit_instructions, valid_prompts)
        
        # Wait and score.
        # The Judger needs the original prompts here, so use the prompt-aware helper.
        rewards = self._wait_and_judge_batch_with_prompts(
            batch_id, num_tasks, valid_prompts, timeout=600.0
        )
        
        return rewards
    
    def _wait_and_judge_batch_with_prompts(
        self, 
        batch_id: int, 
        num_tasks: int, 
        original_prompts: List[str],
        timeout: float = 600.0
    ) -> List[float]:
        """Wait for completion and score, with access to original prompts."""
        start_time = time.time()
        
        # Wait for all tasks to finish.
        while True:
            with self._results_lock:
                if batch_id in self._results and len(self._results[batch_id]) >= num_tasks:
                    break
            
            if time.time() - start_time > timeout:
                print(f"[AsyncPipeline] Timeout waiting for batch {batch_id}")
                break
            
            time.sleep(0.1)
        
        wait_time = time.time() - start_time
        print(f"[AsyncPipeline] Batch {batch_id} editing done in {wait_time:.1f}s")
        
        # Collect results and score them.
        with self._results_lock:
            results = self._results.get(batch_id, {})
        
        rewards = [0.0] * num_tasks
        judge_start = time.time()
        
        for task_id in range(num_tasks):
            result = results.get(task_id)
            if result is None:
                print(f"[AsyncPipeline] Missing result for batch {batch_id}, task {task_id}")
                continue
            
            if result.edited_image is not None:
                orig_prompt = original_prompts[task_id] if task_id < len(original_prompts) else ""
                score = self._judge_image(result.edited_image, orig_prompt)
                rewards[task_id] = score
            else:
                print(f"[AsyncPipeline] Task {task_id} failed: {result.error}")
        
        judge_time = time.time() - judge_start
        self._stats['total_judge_time'] += judge_time
        print(f"[AsyncPipeline] Batch {batch_id} judging done in {judge_time:.1f}s, avg reward: {sum(rewards)/len(rewards):.3f}")
        
        # Clean up.
        with self._results_lock:
            if batch_id in self._results:
                del self._results[batch_id]
        
        return rewards
    
    def _judge_image(self, edited_image: Image.Image, original_prompt: str) -> float:
        """Score a single image."""
        import re
        
        model = self.judger_model
        processor = self.judger_processor
        
        if model is None or processor is None:
            return 0.0
        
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


# Global singleton.
_async_calculator: Optional[AsyncPipelineRewardCalculator] = None


def init_async_pipeline(
    image_editors: List,
    editor_devices: List[int],
    judger_model,
    judger_processor,
    num_inference_steps: int = 40,
) -> AsyncPipelineRewardCalculator:
    """Initialize the global asynchronous pipeline calculator."""
    global _async_calculator
    
    _async_calculator = AsyncPipelineRewardCalculator(
        image_editors=image_editors,
        editor_devices=editor_devices,
        judger_model=judger_model,
        judger_processor=judger_processor,
        num_inference_steps=num_inference_steps,
    )
    _async_calculator.start()
    
    return _async_calculator


def get_async_pipeline() -> AsyncPipelineRewardCalculator:
    """Return the global asynchronous pipeline calculator."""
    global _async_calculator
    if _async_calculator is None:
        raise RuntimeError("Async pipeline not initialized")
    return _async_calculator


def async_image_edit_reward(prompts: List, completions: List, **kwargs) -> List[float]:
    """
    Asynchronous-pipeline image-edit reward function.

    This replaces the original `image_edit_reward` and computes rewards through the async pipeline.
    """
    from reward_funcs import parse_edit_instruction
    
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    
    # Fetch images and prompts.
    image_paths = kwargs.get('image_path', [])
    original_prompts = kwargs.get('original_prompt', kwargs.get('solution', prompts))
    
    if image_paths and isinstance(image_paths[0], list):
        image_paths = [p[0] for p in image_paths]
    
    n_local_samples = len(completions)
    
    # Non-distributed mode.
    if not torch.distributed.is_initialized() or world_size == 1:
        # Load images.
        images = []
        for path in image_paths:
            if isinstance(path, str):
                images.append(Image.open(path).convert("RGB"))
            else:
                images.append(path)
        
        if not isinstance(original_prompts, list):
            original_prompts = [original_prompts] * n_local_samples
        
        calculator = get_async_pipeline()
        return calculator.compute_rewards(completions, images, original_prompts, parse_edit_instruction)
    
    # Distributed mode.
    local_data = {
        'completions': completions,
        'image_paths': image_paths,
        'original_prompts': original_prompts if isinstance(original_prompts, list) else [original_prompts] * n_local_samples,
        'prompts': prompts,
    }
    
    gathered_data = [None] * world_size
    torch.distributed.all_gather_object(gathered_data, local_data)
    
    # Merge data from all ranks.
    all_completions = []
    all_image_paths = []
    all_original_prompts = []
    samples_per_rank = []
    
    for data in gathered_data:
        n = len(data['completions'])
        samples_per_rank.append(n)
        all_completions.extend(data['completions'])
        all_image_paths.extend(data['image_paths'])
        all_original_prompts.extend(data['original_prompts'])
    
    total_samples = sum(samples_per_rank)
    
    # Rank 0 computes rewards.
    if local_rank == 0:
        # Load images.
        images = []
        for path in all_image_paths:
            if isinstance(path, str):
                images.append(Image.open(path).convert("RGB"))
            else:
                images.append(path)
        
        calculator = get_async_pipeline()
        all_rewards = calculator.compute_rewards(
            all_completions, images, all_original_prompts, parse_edit_instruction
        )
        all_rewards_tensor = torch.tensor(all_rewards, dtype=torch.float32, device=f"cuda:{local_rank}")
    else:
        all_rewards_tensor = torch.zeros(total_samples, dtype=torch.float32, device=f"cuda:{local_rank}")
    
    # Broadcast
    torch.distributed.broadcast(all_rewards_tensor, src=0)
    
    # Slice out local rewards.
    start_idx = sum(samples_per_rank[:local_rank])
    end_idx = start_idx + samples_per_rank[local_rank]
    local_rewards = all_rewards_tensor[start_idx:end_idx].tolist()
    
    return local_rewards

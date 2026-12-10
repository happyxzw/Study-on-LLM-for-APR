import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import json
import fire
import time
import traceback
import numpy as np
import random
import torch
from apr_utils import create_model_and_tokenizer, prompt_text, client

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
def save_output(output, path):
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)

def build_prompt(problem, bug_type, examples=None, use_bug_type=False):
    prompt_dir = os.path.join(PROJECT_ROOT, "datasets", "prompt")
    if examples:
        with open(os.path.join(prompt_dir, "repair_prompt_open_source_rag.txt"), encoding="utf-8") as f:
            repair_prompt = f.read()
        return repair_prompt.format(example_bug_1=examples[0]["input"],example_fix_1=examples[0]["output"],example_bug_2=examples[1]["input"],example_fix_2=examples[1]["output"],bug=problem)
    template = "repair_prompt_open_source_type.txt" if use_bug_type else "repair_prompt_open_source.txt"
    with open(os.path.join(prompt_dir, template), encoding="utf-8") as f:
        repair_prompt = f.read()
    return repair_prompt.format(bug=problem, bug_type=bug_type)

def generate_output(
    benchmark_data: str = "",
    benchmark_name: str = "humaneval",
    output_dir: str = "",
    output_file_name: str = "",
    model_type: str = "",
    model_name_or_path: str = "",
    enhance_methods: str = "zero-shot",
    use_bug_type: bool = False,
    examples_path: str = os.path.join(PROJECT_ROOT, "src", "benchmarks", "example.json"),
    num_output: int = 10,
    max_new_tokens: int = 256,
    max_seq_len: int = 1200,
    seed: int = 42,
    generation_batch_size: int = 1,
):

    set_seed(seed)
    if num_output <= 0 or generation_batch_size <= 0:
        raise ValueError("num_output and generation_batch_size must be positive")
    
    with open(benchmark_data, encoding="utf-8") as f:
        benchmark_json = json.load(f)
        
    if not output_dir or not output_file_name:
        raise ValueError("Both output_dir and output_file_name are required")
    output_data_path = os.path.join(output_dir, output_file_name)
    
    os.makedirs(os.path.dirname(output_data_path) or ".", exist_ok=True)
    
    if os.path.exists(output_data_path):
        with open(output_data_path, encoding="utf-8") as f:
            output = json.load(f)
        print(f"Resume from {output_data_path}")
    else:
        output = benchmark_json
    
    output["model"] = model_type
    output["benchmark"] = benchmark_name
           
    print(f"==========Generating output of {benchmark_name} benchmark by {model_type} ==========")
    if "gpt" not in model_type.lower():
        model, tokenizer = create_model_and_tokenizer(model_name_or_path, model_type)
        model.eval()

    all_examples = {}
    if enhance_methods == "few-shot":
        with open(examples_path, encoding= "utf_8") as f:
            all_examples = json.load(f)

    start_time = time.time()
    
    for index, project in enumerate(output["data"]):
        project_data = output["data"][project]
        existing = project_data.get("output", [])
        if not isinstance(existing, list):
            existing = []
            
        output_list = [
            x for x in existing
            if isinstance(x, str) and x.strip()
        ][:num_output]
        if len(output_list) >= num_output:
            print(f"[{index +1}] Skipping {project}, already completed.")
            continue
        
        text = project_data["input"]
        bug_type = benchmark_json.get("data", {}).get(project, {}).get("category")
        
        examples = None
        if enhance_methods == "few-shot":
            example_key = bug_type if use_bug_type else "General"
            examples = all_examples.get(example_key, [])[:2]
        
        origin_prompt = build_prompt(text, bug_type, examples, use_bug_type)
        prompt = prompt_text(origin_prompt, model_type, enhance_methods)
        print(f"{index + 1} generating {project} (existing={len(output_list)})")
        print(f"Prompt:\n{prompt[:500]}\n{'-' * 80}")
        
        requested_count = num_output - len(output_list)
        try:

            if "gpt" in model_type.lower():
                response = client.chat.completions.create(
                    model=model_type,
                    messages=[
                        {"role": "system", "content": "You are an Automatic Program Repair Tool"},
                        {"role": "user", "content": prompt},
                    ],
                    max_tokens=max_new_tokens,
                    n=requested_count,
                    temperature=0.8,
                    top_p=0.95,
                )
                output_list.extend(
                    choice.message.content
                    for choice in response.choices
                    if choice.message.content and choice.message.content.strip()
                )
            else:
                tokenized = tokenizer(
                    prompt,
                    truncation=True,
                    max_length=max_seq_len,
                    padding=False,
                    return_tensors="pt",
                )
                eos_id = tokenizer.eos_token_id
                if eos_id is None and tokenizer.eos_token is not None:
                    eos_id = tokenizer.convert_tokens_to_ids(tokenizer.eos_token)

                pad_id = tokenizer.pad_token_id
                if pad_id is None:
                    pad_id = eos_id

                if pad_id is None:
                    raise ValueError("Tokenizer has neither pad_token_id nor eos_token_id")
                device = next(model.parameters()).device
                tokenized = {key: value.to(device) for key, value in tokenized.items()}
                prompt_length = tokenized["input_ids"].shape[1]
                batch_size = min(generation_batch_size, requested_count)
                no_progress = 0
            
                with torch.inference_mode():
                    while len(output_list) < num_output:
                        count_before_batch = len(output_list)
                        current_batch_size = min(batch_size, requested_count - len(output_list))
                        try:
                            generated_ids = model.generate(
                                    **tokenized,
                                    max_new_tokens=max_new_tokens,
                                    do_sample=True,
                                    temperature=0.8,
                                    top_p=0.95,
                                    num_return_sequences=current_batch_size,
                                    pad_token_id=pad_id,
                                    eos_token_id=eos_id,
                                )
                        except Exception as e:
                            if (not ( isinstance(e, torch.cuda.OutOfMemoryError)or "out of memory" in str(e).lower()) or current_batch_size <= 1):
                                raise
                            batch_size = max(1, current_batch_size // 2)
                            print(f"CUDA OOM for batch size, retrying with {batch_size}")
                            continue
                        for generated_id in generated_ids:
                            decoded = tokenizer.decode(generated_id[prompt_length:], skip_special_tokens=True,)
                            if "deepseekcoder" in model_type.lower():
                                end_brace = decoded.rfind("}")
                                if end_brace >= 0:
                                    decoded = decoded[:end_brace + 1]
        
                            if (isinstance(decoded, str) and bool(decoded.strip())):
                                    output_list.append(decoded)
                        del generated_ids
                        if len(output_list) == count_before_batch:
                            no_progress += 1
                            if no_progress >= 3:
                                raise RuntimeError("generation returned no non-empty candidates ")
                        else:
                             no_progress = 0
                             
                        project_data["output"] = output_list[:num_output]
                        project_data["actual_output_count"] = len(project_data["output"])
                        save_output(output, output_data_path)
                            
                    del tokenized
                    
            project_data["output"] = output_list[:num_output]
            project_data["actual_output_count"] = len(project_data["output"])
            project_data.pop("generation_error", None)
            save_output(output, output_data_path)  
                       
        except Exception as error:
            partial_outputs = output_list
            if not isinstance(partial_outputs, list):
                partial_outputs = existing
            project_data["output"] = list(partial_outputs)
            project_data["actual_output_count"] = len(project_data["output"])
            project_data["generation_error"] = f"{type(error).__name__}: {error}"
            print(f"Generation failed for {project}: {project_data['generation_error']}")
            save_output(output, output_data_path)
            traceback.print_exc()


    output["time"] = int(time.time() - start_time)
    save_output(output, output_data_path)
    print(f"==========Output written to {output_data_path}==========")


if __name__ == "__main__":
    fire.Fire(generate_output)

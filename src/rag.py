from __future__ import absolute_import, division, print_function
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

import json
import torch
import random
import argparse
import warnings
import numpy as np
from scipy import sparse
from apr_utils import create_model_and_tokenizer,prompt_text,client
from sklearn.metrics.pairwise import cosine_similarity
from search_bm25 import build
from sklearn.feature_extraction.text import TfidfVectorizer
import pickle
warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

     
def get_embedding_TFIDF(think_dataset):
    save_dir = PROJECT_ROOT / "datasets" / "rag" 
    os.makedirs(save_dir, exist_ok=True)

    vec_path = os.path.join(save_dir, "tfidf_vectorizer.pkl")
    matrix_path = os.path.join(save_dir, "tfidf_matrix.npz")
    files_path = os.path.join(save_dir, "tfidf_files.json")

    files = list(think_dataset.keys())
    corpus = [think_dataset[f]["buggy"] for f in files]

    vectorizer = TfidfVectorizer(
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9_]",
        lowercase=False,
        max_features=5000
    )

    print(f"Fitting TF-IDF on {len(corpus)} documents...")

    # 保持 sparse matrix，不要 toarray()
    tfidf_matrix = vectorizer.fit_transform(corpus)

    print("TF-IDF fitted")
    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("TF-IDF matrix shape:", tfidf_matrix.shape)
    print("Non-zero values:", tfidf_matrix.nnz)

    # 保存 vectorizer
    with open(vec_path, "wb") as f:
        pickle.dump(vectorizer, f)

    # 保存 sparse TF-IDF matrix
    sparse.save_npz(matrix_path, tfidf_matrix)

    # 保存文件名对应关系
    with open(files_path, "w") as f:
        json.dump(files, f)

    print(f"Saved TF-IDF vectorizer to {vec_path}")
    print(f"Saved TF-IDF matrix to {matrix_path}")
    print(f"Saved TF-IDF files to {files_path}")

    return vectorizer, tfidf_matrix, files

def get_example_topk_tfidf(
    args,
    vectorizer,
    tfidf_matrix,
    files,
    buggy
):
    # 当前 bug 转成 TF-IDF
    buggy_vec = vectorizer.transform([buggy])

    # 直接和整个 sparse matrix 算 cosine similarity
    similarities = cosine_similarity(
        buggy_vec,
        tfidf_matrix
    )[0]

    k = min(args.n_example, len(similarities))

    # 不需要完整 argsort，只找 Top-K
    topk = np.argpartition(
        similarities,
        -k
    )[-k:]

    # 再把 Top-K 按相似度从高到低排序
    topk = topk[np.argsort(similarities[topk])[::-1]]
    selected_points = [files[i] for i in topk]
    selected_scores = similarities[topk]

    return selected_points, selected_scores

def extract_buggy_snippet(buggy_code, fix_code, location, tokenizer, max_tokens=800, context_lines=15):

    if tokenizer is None:
        full_length = len((buggy_code + fix_code).split())
    else:
        full_length = len(tokenizer.tokenize(buggy_code + fix_code))
    if full_length <= max_tokens:
        return buggy_code, fix_code 

    lines_buggy = buggy_code.split('\n')
    lines_fix = fix_code.split('\n')
    if not location:
        return buggy_code[:max_tokens], fix_code[:max_tokens]
    
    buggy_line = location[0]
    start = max(0, buggy_line - context_lines)
    end = min(len(lines_buggy), buggy_line + context_lines)
    
    snippet_buggy = '\n'.join(lines_buggy[start:end])
    snippet_fix = '\n'.join(lines_fix[start:end])
    return snippet_buggy, snippet_fix

def rag_repair(args, think_dataset, inference_files, tokenizer, model, vectorizer=None, tfidf_matrix=None, files=None, bm25_engine=None, bm25_temp_path=None):
    prompt_name = {
        "rag": "repair_prompt_open_source_rag.txt",
        "cot": "repair_prompt_cot.txt",
    }.get(args.enhance_methods)
    if prompt_name:
        prompt_path = PROJECT_ROOT / "datasets" / "prompt" / prompt_name
        with prompt_path.open(encoding="utf-8") as f:
            repair_prompt = f.read()
    try:
        with open(f"{args.output_dir}/{args.output_file_name}","r") as f:
            repair = json.load(f)
    except FileNotFoundError:
        repair = {}

    total = 0
    skip_no_buggy = 0
    skip_example = 0
    skip_length = 0
    all_sim_records = []
    
    for file, bug in inference_files.items():
        examples = []
        total += 1
        if ("data" in repair and file in repair["data"] and len(repair["data"][file]["output"]) >= args.num_output):
            print(f"Skip {file}")
            continue
        buggy_code = bug.get("buggy") or bug.get("input", "")
        if not buggy_code:
            print(f"Warnisssng: No buggy code found for {file}")
            skip_no_buggy += 1
            continue

        if args.enhance_methods == "rag":
            if args.select == "TopK":
                examples, sim_scores = get_example_topk_tfidf(args,vectorizer, tfidf_matrix, files, buggy_code)
                all_sim_records.append({
                    "file": file,
                    "max_sim": float(max(sim_scores)),
                    "category": bug["category"]
                })
            elif args.select == "bm25":
                bug_fix_pairs, sim_scores = bm25_engine.search(buggy_code,top_k=args.n_example)
                examples = [item["file"] for item in bug_fix_pairs]
                all_sim_records.append({
                    "file": file,
                    "max_sim": float(max(sim_scores)) if sim_scores else 0.0,
                    "category": bug["category"]
                })
            else:
                examples = np.random.choice(list(think_dataset.keys()), args.n_example)

            print(f"examples: {examples}, sim_scores: {sim_scores}")
            print(f"think_dataset keys sample: {list(think_dataset.keys())[:5]}")
            print(f"examples[0] in think_dataset: {examples[0] in think_dataset}")

            example_bug_1, example_fix_1 = extract_buggy_snippet(
                    think_dataset[examples[0]]["buggy"],
                    think_dataset[examples[0]]["fix"],
                    think_dataset[examples[0]].get("location", []),
                    tokenizer
                )
            example_bug_2, example_fix_2 = extract_buggy_snippet(
                        think_dataset[examples[1]]["buggy"],
                        think_dataset[examples[1]]["fix"],
                        think_dataset[examples[1]].get("location", []),
                        tokenizer
                )     
            origin_prompt = repair_prompt.format(example_bug_1=example_bug_1,example_fix_1=example_fix_1,example_bug_2=example_bug_2,example_fix_2=example_fix_2,bug=buggy_code)
        elif args.enhance_methods == "cot":
            origin_prompt = repair_prompt.format(bug=buggy_code)
        
        if "data" in repair and file in repair["data"]:
            repair_results = repair["data"][file]["output"]
        else:
            repair_results = []
  
        prompt = prompt_text(origin_prompt, args.model_type, args.enhance_methods)
        print("="*80)
        print("BUG:", file)
        print("prompt chars:", len(origin_prompt))
        print("prompt preview:", origin_prompt[:500])
        print("="*80)

        repair_result = []
        print(f"Starting generation for {file}...")  
        buggy_length = len(tokenizer.encode(buggy_code)) if tokenizer else 200
        max_new_tokens = min(1024, buggy_length + 300) if args.enhance_methods== "cot" else buggy_length + 100
        
        if 'gpt' in args.model_type:
                for retry in range(3):
                    remaining = args.num_output - len(repair_results)
                    if remaining <= 0:
                        continue
                    try:
                        raw_outputs = client.chat.completions.create(
                            model=args.model_type,
                            messages = [
                                {"role": "system", "content": prompt}, 
                                {"role": "user", "content": origin_prompt}
                            ],
                            max_tokens=max_new_tokens,
                            n=remaining,
                            temperature=args.temperature,                       
                            top_p=args.p, 
                            timeout=150
                        )
                        print("DEBUG raw_outputs type:", type(raw_outputs))
                        print("DEBUG raw_outputs:", repr(raw_outputs)[:1000])
                        break
                    except Exception as e:
                        print(f"{file} retry {retry+1}: {e}")
                        if retry == 2:
                            raise
                        time.sleep(10)
                for choice in raw_outputs.choices:
                        output = choice.message.content
                        if "// End" in output:
                            output = output[:output.find("// End")].strip()
                        if "}" in output:
                            output = output[:output.rfind("}")+1]
                        repair_results.append(output)
        else:
                inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
                buggy_length = tokenizer.encode(buggy_code, return_tensors="pt").to(model.device).shape[1]
                total_input_tokens = inputs.shape[1]
                model_max_length = tokenizer.model_max_length 
                if total_input_tokens + buggy_length + 100 >= model_max_length:
                        print(f"Skipping {file}: token length {total_input_tokens} exceeded")
                        repair_result.append({"output": "# Token size exceeded.", "valid": False})
                        skip_length += 1
                        continue
                
                chunk = args.gen_chunk if args.gen_chunk > 0 else args.num_output
                while len(repair_results) < args.num_output:
                    k = min(args.num_output - len(repair_results), chunk)
                    try:
                        raw_outputs = model.generate(
                            inputs,
                            max_new_tokens=max_new_tokens,
                            do_sample=True,
                            top_p=args.p,
                            temperature=args.temperature,
                            num_return_sequences=k,
                            eos_token_id=tokenizer.eos_token_id,
                            pad_token_id=tokenizer.eos_token_id
                        )
                    except RuntimeError as e:
                        if k == 1 or "out of memory" not in str(e).lower():
                            raise
                        torch.cuda.empty_cache()
                        chunk = max(1, k // 2)
                        print(f"  OOM at num_return_sequences={k}，降到 {chunk} 重试", flush=True)
                        continue
                    for seq in raw_outputs:
                        output = tokenizer.decode(seq[len(inputs[0]):])
                        if "// End" in output:
                            output = output[:output.find("// End")].strip()
                        if "}" in output:
                            output = output[:output.rfind("}") + 1]
                        repair_results.append(output)
                    del raw_outputs
        if "data" not in repair:
                repair["data"] = {}

        repair["data"][file] = {
                "input": buggy_code,
                "function range": bug.get("function range", ""),
                "category": bug["category"],
                "output": repair_results,
                "examples": examples,
        }

        print(f"Saving repair results to: {args.output_dir}{args.output_file_name}")
        with open(os.path.join(args.output_dir, args.output_file_name), 'w') as f:
            json.dump(repair, f, indent=4)
        print(f"Saved {file}, total outputs: {len(repair_results)}")
        
   
    import pandas as pd
    df = pd.DataFrame(all_sim_records)
    # all_sim_records 只在真正生成过的文件上 append。续跑时如果整个 benchmark 都已完成
    # （每个文件都在上面 continue 跳过），df 就是空的、没有 max_sim 列，直接 describe()
    # 会抛 KeyError 让整个进程以非零码退出。这不是错误，只是没有新样本可统计。
    if "max_sim" in df.columns:
        print(df["max_sim"].describe())
        suspicious = df[df["max_sim"] > 0.9]
        print(suspicious)
        df.to_csv(PROJECT_ROOT / "tfidf_pipeline_sim_distribution.csv", index=False)
    else:
        print(f"没有新生成的样本（该 benchmark 此前已完成），跳过相似度统计")
    print(f"总计: {total}")
    print(f"无buggy代码跳过: {skip_no_buggy}")
    print(f"无示例跳过: {skip_example}")
    print(f"token超长跳过: {skip_length}")
    print(f"成功处理: {total - skip_no_buggy - skip_example - skip_length}")


def load_json_data(path):
    with open(path, "r") as f:
        content = json.load(f)
    return content["data"] if "data" in content else content

def build_datasets(args):
    print(f"Target dataset: {args.benchmark_name}")
    inference_dataset = load_json_data(args.benchmark_data)
    if args.enhance_methods != "rag":
        print(f"Successfully loaded {len(inference_dataset)} cases for inference.")
        return inference_dataset, {}
    if not any(k in args.benchmark_name for k in ("defects4j", "quixbugs-java", "humaneval")):
        raise ValueError(f"Unknown dataset: {args.benchmark_name}")
    think_dataset = {}
    megadiff_path = Path(os.environ.get("MEGADIFF_PATH", PROJECT_ROOT / "datasets" / "megadiff_corpus.jsonl"))
    with megadiff_path.open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            think_dataset[item["id"]] = {
                "buggy": item["buggy"],
                "fix": item["fix"],
                "diff": item["diff"]
            }

    print(f"Successfully loaded {len(inference_dataset)} cases for inference.")
    print(f"Successfully loaded {len(think_dataset)} cases for think/retrieval pool.")
    
    return inference_dataset, think_dataset

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_name", type=str, default="defects4j", help="Dataset to use for clustering and example selection, current support: defects4j, quixbugs-java, humaneval")
    parser.add_argument("--benchmark_data", type=str, default="defects4j", help="Dataset to use for clustering and example selection, current support: defects4j, quixbugs-java, humaneval")
    parser.add_argument("--select", type=str, default="TopK", help="Retrieval strategy: TopK (TF-IDF) or bm25")
    parser.add_argument('--model_type', help='model to use for code translation. should be one of [CodeGeeX,StarCoder,CodeGen,TB-Airoboros,TB-Vicuna,LLaMa,CodeLLama]', required=True, type=str)
    parser.add_argument("--n_example", type=int, default=2)
    parser.add_argument("--num_output", type=int, default=10)
    parser.add_argument("--gen_chunk", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument('--enhance_methods', type=str, default="rag")
    parser.add_argument('--p', help='Only the most probable tokens with probabilities that add up to top_p or higher are considered during decoding. The valid range is 0.0 to 1.0. 1.0 is equivalent to disabled and is the default. Only applies to sampling mode. Also known as nucleus sampling.', type=float, default=0.95)
    parser.add_argument('--temperature', help='A value used to warp next-token probabilities in sampling mode. Values less than 1.0 sharpen the probability distribution, resulting in "less random" output. Values greater than 1.0 flatten the probability distribution, resulting in "more random" output. A value of 1.0 has no effect and is the default. The allowed range is 0.0 to 2.0.', type=float, default=0.8)
    
    # model
    parser.add_argument("--model_name_or_path", type=str, help="The model checkpoint for weights initialization.")       
    parser.add_argument("--output_dir", default="output", type=str)
    parser.add_argument("--output_file_name", default="output.json", type=str)
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--num_gpus", type=int, default=1)

    args = parser.parse_args()
    print(f"CUDA available: {torch.cuda.is_available()}, device_count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    set_seed(args.seed)
    if 'gpt' in args.model_type:
        model, tokenizer = None, None
    else:
        model, tokenizer = create_model_and_tokenizer(args.model_name_or_path, args.model_type)
    os.makedirs(args.output_dir, exist_ok=True)
    
    inference_dataset, think_dataset = build_datasets(args)
    
    bm25_engine = None
    vectorizer = None
    tfidf_matrix = None
    files = None
    bm25_temp_path = None

    if args.enhance_methods == "rag":
        if args.select == "TopK":
            vectorizer, tfidf_matrix, files = get_embedding_TFIDF(think_dataset)
        elif args.select == "bm25":
            bm25_temp_path = PROJECT_ROOT / "datasets" / "rag" / "bm25_index"
            bm25_engine = build(think_dataset,bm25_temp_path)

    if torch.cuda.is_available() and getattr(args, 'num_gpus', 1) > 1 and 'gpt' not in args.model_type:
        bug_items = sorted(inference_dataset.items())
        chunk_size = (len(bug_items) + args.num_gpus - 1) // args.num_gpus
        gid = getattr(args, 'gpu_id', 0)
        my_chunk = dict(bug_items[gid * chunk_size: (gid + 1) * chunk_size])
        inference_dataset = my_chunk
        if f"_gpu{gid}" not in args.output_file_name:
            args.output_file_name = args.output_file_name.replace(".json", f"_gpu{gid}.json")
        print(f"GPU {gid}/{args.num_gpus}: {len(my_chunk)} bugs -> {args.output_file_name}")

    rag_repair(args, think_dataset, inference_dataset, tokenizer, model, vectorizer=vectorizer, tfidf_matrix=tfidf_matrix, files=files, bm25_engine=bm25_engine, bm25_temp_path=bm25_temp_path if args.select == "bm25" else None)


if __name__=="__main__":
    main()
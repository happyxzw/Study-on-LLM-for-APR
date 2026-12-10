
# import os
# import argparse
# import json
# from tqdm import tqdm
# import pickle
# import random
# import csv
# import time
# import difflib

# from beir.datasets.data_loader import GenericDataLoader
# from beir.retrieval.evaluation import EvaluateRetrieval
# from beir.retrieval.search.lexical import BM25Search as BM25


# def build(think_dataset, temp_dir):
#     # corpus and query file have to be plain text files
#     print("Building bm25 corpus")
#     os.makedirs(temp_dir, exist_ok=True)
    
#     corpus_path = os.path.join(temp_dir, "corpus.jsonl")
#     bug_fix_path = open(os.path.join(temp_dir, "bug_fix_pairs.jsonl"), "w")
#     with open(corpus_path, "w") as f, \
#          open(pairs_path, "w") as f2: 
#             for i, (file, data) in enumerate(think_dataset.items()):
#                 f.write(json.dumps({
#                     "_id": str(i),
#                     "text": data["buggy"].strip()
#                 }) + "\n")
#                 f2.write(json.dumps({
#                     "_id": str(i),
#                     "file": file,
#                     "buggy_function": data["buggy"].strip(),
#                     "fixed_function": data["fix"].strip()
#                 }) + "\n")

import os
import json

from beir.datasets.data_loader import GenericDataLoader
from beir.retrieval.evaluation import EvaluateRetrieval
from beir.retrieval.search.lexical import BM25Search as BM25


class BM25Retriever:

    def __init__(self,think_dataset,temp_dir,index_name="megadiff_bm25",hostname="localhost:9200"):

        self.temp_dir = temp_dir
        self.index_name = index_name
        self.hostname = hostname

        os.makedirs(temp_dir,exist_ok=True)

        self.corpus_path = os.path.join(temp_dir,"corpus.jsonl")
        self.query_path = os.path.join(temp_dir,"query.jsonl")
        self.qrels_path = os.path.join(temp_dir,"res.tsv")

        self.id_to_pair = {}
        self.build_corpus(think_dataset)
        print("Loading corpus...")
        
        self.corpus, _, _ = GenericDataLoader(
                corpus_file=self.corpus_path,
                query_file=self.query_path,
                qrels_file=self.qrels_path
            ).load_custom()
        
        print(f"Loaded {len(self.corpus)} documents")

        print("Initializing BM25 index...")
        
        self.model = BM25(index_name=self.index_name,hostname=self.hostname,initialize=True)
        self.retriever = EvaluateRetrieval(self.model,k_values=[100])
        
        print("BM25 ready.")


    def build_corpus(self, think_dataset):

        print("Building BM25 corpus...")

        with open(self.corpus_path,"w",encoding="utf-8") as f:

            for i, (file, data) in enumerate(think_dataset.items()):

                doc_id = str(i)
                buggy = data["buggy"].strip()
                f.write(
                    json.dumps(
                        {
                            "_id": doc_id,
                            "text": buggy
                        },
                        ensure_ascii=False
                    )
                    + "\n"
                )
                self.id_to_pair[doc_id] = {
                    "file": file,
                    "buggy_function": buggy,
                    "fixed_function": data["fix"].strip()
                }

        print(f"Corpus size: {len(self.id_to_pair)}")


    def search(self,query,top_k=2):

        with open(self.query_path,"w",encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "_id": "0",
                        "text": query
                    },
                    ensure_ascii=False
                )
                + "\n"
            )

        with open(self.qrels_path,"w",encoding="utf-8") as f:

            f.write("q\td\ts\n")
            f.write("0\t0\t1\n")

        _, queries, _ = GenericDataLoader(
            corpus_file=self.corpus_path,
            query_file=self.query_path,
            qrels_file=self.qrels_path
        ).load_custom()

        results = self.retriever.retrieve(self.corpus,queries)
        scores_dict = results["0"]
        ranking = sorted(scores_dict.items(),key=lambda x:x[1],reverse=True)[:top_k]
        examples = []
        scores = []

        for doc_id, score in ranking:
            examples.append(self.id_to_pair[doc_id])
            scores.append(float(score))

        return examples, scores


def build(think_dataset,temp_dir):
    return BM25Retriever(think_dataset,temp_dir)

# def get_example_topk_bm25(temp_path, save_name, top_k):
#     index_list = []
#     score_list = []
#     with open(save_name, 'rb') as file:
#         data = pickle.load(file)
#         for key, values in data.items():
#             sorted_dict = sorted(values.items(), key=lambda x: x[1], reverse=True)
#             for index, scores in sorted_dict[:top_k]:
#                 index_list.append(index)
#                 score_list.append(scores)

#     top_k_code = []
#     bug_fix_pairs_file = os.path.join(temp_path, "bug_fix_pairs.jsonl")
#     with open(bug_fix_pairs_file, 'rb') as f:
#         for line in f:
#             data = json.loads(line)
#             if data["_id"] in index_list:
#                 top_k_code.append(data)

#     bug_fix_pairs = []
#     for index in index_list:
#         for code in top_k_code:
#             if code["_id"] == index:
#                 bug_fix_pairs.append(code)
#                 break
#     return bug_fix_pairs, score_list


def bm25_main(
    query_str,
    save_name="/home/chenshiping/ReAPR-main/BM25/BM25-result.pkl",
    temp_path="/home/chenshiping/ReAPR-main/BM25/beir",
    top_k=2
):

    fq = open(os.path.join(temp_path, "query.jsonl"), "w")
    fq.write(json.dumps({"_id": str(0), "text": query_str}) + "\n")
    fq.flush()  # 刷新缓冲区
    fq.close()  # 关闭文件

    fr = open(os.path.join(temp_path, "res.tsv"), "w")
    csv_fr = csv.writer(fr, delimiter='\t')
    fr.write("q\td\t\s\n")
    csv_fr.writerow([str(0), str(0), 1])
    fr.flush()  # 刷新缓冲区
    fr.close()  # 关闭文件

    # current_path = os.path.abspath(__file__)
    # path = os.path.dirname(current_path) + '/' + args.temp_path
    path = temp_path
    corpus, queries, qrels = GenericDataLoader(
        corpus_file=os.path.join(path, "corpus.jsonl"),
        query_file=os.path.join(path, "query.jsonl"),
        qrels_file=os.path.join(path, "res.tsv")
    ).load_custom()

    model = BM25(index_name="reapr", hostname="localhost:9200", initialize=True)
    retriever = EvaluateRetrieval(model, k_values=[10])

    results = retriever.retrieve(corpus, queries)
    pickle.dump(results, open(save_name, "wb"))

    bug_fix_pairs, sim_scores = get_example_topk_bm25(temp_path, save_name, top_k)
    return bug_fix_pairs, sim_scores

"""   

import os
import json
import re
import pickle
from rank_bm25 import BM25Okapi


# def simple_code_tokenize(code_str): #简单的代码分词：拆出标识符，并尝试拆开 camelCase
#     
#     tokens = re.findall(r'[A-Za-z]+|\d+', code_str)
#     sub_tokens = []
#     for t in tokens:
#         parts = re.findall(r'[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z]|$)', t)
#         sub_tokens.extend(parts if parts else [t])
#     return [tok.lower() for tok in sub_tokens]

TOKEN_PATTERN = re.compile(
    r"[A-Za-z_][A-Za-z0-9_]*|[^\sA-Za-z0-9_]"
)

def bm25_tokenize(text):
    return TOKEN_PATTERN.findall(text)

def build(datas):
    print("========== BUILD BM25 ==========")
    print("datas type:", type(datas))
    print("datas length:", len(datas))
    print("datas keys:", list(datas.keys())[:10])
    bug_fix_pairs = []
    tokenized_corpus = []
    for i, (file, data) in enumerate(datas.items()):
        buggy = data["buggy"].strip()
        bug_fix_pairs.append({
            "_id": str(i),
            "file": file,
            "buggy": buggy,
            "fix": data["fix"].strip()
        })
        tokenized_corpus.append(bm25_tokenize(buggy))

    bm25 = BM25Okapi(tokenized_corpus)
    engine = {"bm25": bm25, "bug_fix_pairs": bug_fix_pairs}


    return engine

def get_example_topk_bm25(engine, query_str, valid_items=None, top_k=2):

    print("========== BM25 DEBUG ==========")
    print("engine is None:", engine is None)
    print("engine keys:", engine.keys() if engine else None)
    print("bug_fix_pairs length:", len(engine["bug_fix_pairs"]))
    print("first item:", engine["bug_fix_pairs"][0])

    tokenized_query = bm25_tokenize(query_str)
    scores = engine["bm25"].get_scores(tokenized_query)

    if valid_items is not None:
        valid_set = {item["file"] for item in valid_items}
        print("valid_items length:", len(valid_items))
        print("valid_set sample:", list(valid_set)[:5])
        print(
        "BM25 files sample:",
        [item["file"] for item in engine["bug_fix_pairs"][:5]]
    )
        candidates = [i for i, item in enumerate(engine["bug_fix_pairs"])if item["file"] in valid_set]
        print("candidate count:", len(candidates))
    else:
        candidates = list(range(len(scores)))

    ranked_idx = sorted(candidates,key=lambda i: scores[i],reverse=True)
    examples,sim_scores = [],[]
    for idx in ranked_idx[:top_k]:
        item = engine["bug_fix_pairs"][idx]
        examples.append(item["file"])
        sim_scores.append(float(scores[idx]))

    return examples, sim_scores
"""
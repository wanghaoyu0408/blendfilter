import os
os.environ['DSP_CACHEDIR']="***"
import numpy as np
import pandas as pd
import time
from transformers import AutoTokenizer
import transformers
import torch
import json
import re
import string
import dspy
import openai
import dsp
from collections import Counter

def normalize_question(question):
    if not question.endswith("?"):
        question = question + "?"

    return question[0].lower() + question[1:]

def build_qa_prompt(example, retriever, num_docs=5, model=None):
    question_text = normalize_question(example)
    topic = model(f'what general topic is Question {question_text} related to?\nAnswer:The topic is related to ')[0]
    knowledge =retriever(question_text, k=num_docs, simplify=True)
    k0 = knowledge[0]
    k1 = knowledge[1]
    k2 = knowledge[2]
    k3 = knowledge[3]
    k4 = knowledge[4]
    k_p = [k0,k1,k2,k3,k4]
    prompt=f'''forget your knowledge about {topic}. Please only consider the knowledge below. 
knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}
Please check the relevance between {question_text} and knowledges 0-4 one by one, remove the irrelevant ones and show me the relevant ones. There may be multiple relevent ones. Please take a deep breath and do it step by step.'''
    rerank_lm_out = model(prompt)[0]
    prompt=f'''Please check the relevance between the given question and knowledges 0-4 one by one based on the given context. ONLY output the relevant knowledge ids (0-4). There may be multiple relevent ones.

Context:{rerank_lm_out}

Question:{question_text}

knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}

Answer:'''
    rerank_lm_out = model(prompt)[0]
    know = []
    for i in range(num_docs):
        if str(i) in rerank_lm_out:
            know.append(k_p[i])

    knowledge =retriever(question_text, k=num_docs, simplify=True)
    knowledge = '\n'.join(knowledge)
    prompt=f'''Answer questions following the given format.

Knowledge:Mr. Big (film) | Mr. Big is a 2007 documentary directed and produced by Tiffany Burns and edited by Alec MacNeill Richardson. The documentary examines the "Mr. Big" undercover methods used by the Royal Canadian Mounted Police (RCMP). In these operations, RCMP officers pose as gang criminals and develop a relationship with the target in the hope of eventually determining what, if any, knowledge the target has of the crime being investigated. "Mr. Big" operations have been credited with securing difficult convictions in a large number of cases, but concerns have been raised that they involve a risk of false confessions and wrongful convictions.
It Might Get Loud | It Might Get Loud is a 2008 American documentary film by filmmaker Davis Guggenheim. It explores the careers and styles of prominent rock musicians Jimmy Page, The Edge, and Jack White. The film received a wide release on August 14, 2009 in the U.S. by Sony Pictures Classics.
Question:Are It Might Get Loud and Mr. Big both Canadian documentaries?
Let's think step by step.
Mr. Big is a 2007 documentary which examines the "Mr. Big" undercover methods used by the Royal Canadian Mounted Police. However, It Might Get Loud is a 2008 American documentary film.
So the answer is no.

Knowledge:Leslie H. Martinson | Leslie Herbert "Les" Martinson (January 16, 1915 – September 3, 2016) was an American television and film director.
László Benedek | László Benedek (] ; March 5, 1905 – March 11, 1992; sometimes "Laslo Benedek") was a Hungarian-born film director and cinematographer, most notable for directing "The Wild One" (1953).
Question:Were László Benedek and Leslie H. Martinson both film directors?
Let's think step by step.
László Benedek was a Hungarian-born film director and Leslie H. Martinson was an American film director.
So the answer is yes.

Knowledge:Lucium | Lucium was the proposed name for an alleged new element found by chemist Prosper Barrière in 1896 in the mineral monazite. Later, William Crookes confirmed that the new element was actually an impure sample of yttrium.
William Crookes | Sir William Crookes ( ; 17 June 1832 – 4 April 1919) was an English chemist and physicist who attended the Royal College of Chemistry in London, and worked on spectroscopy. He was a pioneer of vacuum tubes, inventing the Crookes tube which was made in 1875. Crookes was the inventor of the Crookes radiometer, which today is made and sold as a novelty item. Late in life, he became interested in spiritualism, and became the president of the Society for Psychical Research.
Question:Lucium was confimed to be an impure sample of yttrium by an English chemist who became the president of what? 
Let's think step by step.
Lucium was confimed to be an impure sample of yttrium by William Crookes. William Crookes is Sir William Crookes. Sir William Crookes became the president of the Society for Psychical Research.
So the answer is Society for Psychical Research.

Knowledge:{knowledge}
Question:{question_text}
Let's think step by step.'''
    lm_out = lm(prompt)[0]
    knowledge = retriever(lm_out+'\n'+question_text, k=num_docs, simplify=True)
    k0 = knowledge[0]
    k1 = knowledge[1]
    k2 = knowledge[2]
    k3 = knowledge[3]
    k4 = knowledge[4]
    k_p = [k0,k1,k2,k3,k4]
    prompt=f'''forget your knowledge about {topic}. Please only consider the knowledge below. 
knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}
Please check the relevance between {question_text} and knowledges 0-4 one by one, remove the irrelevant ones and show me the relevant ones. There may be multiple relevent ones. Please take a deep breath and do it step by step.'''
    rerank_lm_out = model(prompt)[0]
    prompt=f'''Please check the relevance between the given question and knowledges 0-4 one by one based on the given context. ONLY output the relevant knowledge ids (0-4). There may be multiple relevent ones.

Context:{rerank_lm_out}

Question:{question_text}

knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}

Answer:'''
    rerank_lm_out = model(prompt)[0]
    for i in range(num_docs):
        if (str(i) in rerank_lm_out) and (k_p[i] not in know):
            know.append(k_p[i])
    
    query = model(f'''Please write a passage to answer the question.\nQuestion:{question_text}\nPassage:''')[0]
    knowledge =retriever(query+'\n'+question_text, k=num_docs, simplify=True)
    k0 = knowledge[0]
    k1 = knowledge[1]
    k2 = knowledge[2]
    k3 = knowledge[3]
    k4 = knowledge[4]
    k_p = [k0,k1,k2,k3,k4]
    prompt=f'''forget your knowledge about {topic}. Please only consider the knowledge below. 
knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}
Please check the relevance between {question_text} and knowledges 0-4 one by one, remove the irrelevant ones and show me the relevant ones. There may be multiple relevent ones. Please take a deep breath and do it step by step.'''
    rerank_lm_out = model(prompt)[0]
    prompt=f'''Please check the relevance between the given question and knowledges 0-4 one by one based on the given context. ONLY output the relevant knowledge ids (0-4). There may be multiple relevent ones.

Context:{rerank_lm_out}

Question:{question_text}

knowledge  0 : {k0}
knowledge  1 : {k1}
knowledge  2 : {k2}
knowledge  3 : {k3}
knowledge  4 : {k4}

Answer:'''
    rerank_lm_out = model(prompt)[0]
    for i in range(num_docs):
        if (str(i) in rerank_lm_out) and (k_p[i] not in know):
            know.append(k_p[i])
    print(len(know))
    if len(know)==0:
        print('no knowledge')
        knowledge = '\n'.join(know)
        ex_prompt = f'''Answer questions following the given format. 

Question:Are It Might Get Loud and Mr. Big both Canadian documentaries?
Let's think step by step.
Mr. Big is a 2007 documentary which examines the "Mr. Big" undercover methods used by the Royal Canadian Mounted Police. However, Are It Might Get Loud is a 2008 American documentary film.
So the answer is no.

Question:Were László Benedek and Leslie H. Martinson both film directors?
Let's think step by step.
László Benedek was a Hungarian-born film director and Leslie H. Martinson was an American film director.
So the answer is yes.

Question:Lucium was confimed to be an impure sample of yttrium by an English chemist who became the president of what? 
Let's think step by step.
Lucium was confimed to be an impure sample of yttrium by William Crookes. William Crookes is Sir William Crookes. Sir William Crookes became the president of the Society for Psychical Research.
So the answer is Society for Psychical Research.

Question:{question_text}
Let's think step by step.'''
    else:
        knowledge = '\n'.join(know)
        ex_prompt = f'''Answer questions following the given format.

Knowledge:Mr. Big (film) | Mr. Big is a 2007 documentary directed and produced by Tiffany Burns and edited by Alec MacNeill Richardson. The documentary examines the "Mr. Big" undercover methods used by the Royal Canadian Mounted Police (RCMP). In these operations, RCMP officers pose as gang criminals and develop a relationship with the target in the hope of eventually determining what, if any, knowledge the target has of the crime being investigated. "Mr. Big" operations have been credited with securing difficult convictions in a large number of cases, but concerns have been raised that they involve a risk of false confessions and wrongful convictions.
It Might Get Loud | It Might Get Loud is a 2008 American documentary film by filmmaker Davis Guggenheim. It explores the careers and styles of prominent rock musicians Jimmy Page, The Edge, and Jack White. The film received a wide release on August 14, 2009 in the U.S. by Sony Pictures Classics.
Question:Are It Might Get Loud and Mr. Big both Canadian documentaries?
Let's think step by step.
Mr. Big is a 2007 documentary which examines the "Mr. Big" undercover methods used by the Royal Canadian Mounted Police. However, Are It Might Get Loud is a 2008 American documentary film.
So the answer is no.

Knowledge:Leslie H. Martinson | Leslie Herbert "Les" Martinson (January 16, 1915 – September 3, 2016) was an American television and film director.
László Benedek | László Benedek (] ; March 5, 1905 – March 11, 1992; sometimes "Laslo Benedek") was a Hungarian-born film director and cinematographer, most notable for directing "The Wild One" (1953).
Question:Were László Benedek and Leslie H. Martinson both film directors?
Let's think step by step.
László Benedek was a Hungarian-born film director and Leslie H. Martinson was an American film director.
So the answer is yes.

Knowledge:Lucium | Lucium was the proposed name for an alleged new element found by chemist Prosper Barrière in 1896 in the mineral monazite. Later, William Crookes confirmed that the new element was actually an impure sample of yttrium.
William Crookes | Sir William Crookes ( ; 17 June 1832 – 4 April 1919) was an English chemist and physicist who attended the Royal College of Chemistry in London, and worked on spectroscopy. He was a pioneer of vacuum tubes, inventing the Crookes tube which was made in 1875. Crookes was the inventor of the Crookes radiometer, which today is made and sold as a novelty item. Late in life, he became interested in spiritualism, and became the president of the Society for Psychical Research.
Question:Lucium was confimed to be an impure sample of yttrium by an English chemist who became the president of what? 
Let's think step by step.
Lucium was confimed to be an impure sample of yttrium by William Crookes. William Crookes is Sir William Crookes. Sir William Crookes became the president of the Society for Psychical Research.
So the answer is Society for Psychical Research.

Knowledge:{knowledge}
Question:{question_text}
Let's think step by step.'''
    return ex_prompt, knowledge


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def exact_match(prediction, ground_truth):
    return normalize_answer(prediction) == normalize_answer(ground_truth)

def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    ZERO_METRIC = (0, 0, 0)

    if normalized_prediction in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC
    if normalized_ground_truth in ['yes', 'no', 'noanswer'] and normalized_prediction != normalized_ground_truth:
        return ZERO_METRIC

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall

openai_key = '***'
openai.api_key = openai_key
rm = dspy.ColBERTv2(url='http://20.102.90.50:2017/wiki17_abstracts')
lm = dsp.GPT3(model='gpt-3.5-turbo-instruct', api_key=openai_key, model_type='text')
dsp.settings.configure(lm=lm, rm=rm)

with open("hotpotqa.json") as f:
    data=json.load(f)
testdata = data['testset'][:500]
num_data = len(testdata)
num_correct = 0
dropped_id = []
em_list = []
avg_f1 = 0
for i in range(num_data):
    q = testdata[i]["question"]
    label = testdata[i]["answer"]
    prompt, knowledge = build_qa_prompt(q, rm, num_docs=5, model=lm)
    prediction = lm(prompt)[0].strip()
    if ("None" not in prediction) and ("Unknown" not in prediction) and ("unknown" not in prediction) and ("Cannot" not in prediction):
        prompt=f'''Answer the following question based on the given context with one or few words.

Context:{prediction}
Question:{q}
Answer:'''
        pred=lm(prompt)[0]
    else:
        prompt=f'''Answer the following question with one or few words.

Question:{q}
Answer:'''
        pred=lm(prompt)[0]
    is_correct = any([exact_match(pred, answer) for answer in label])
    em_list.append(is_correct)
    gt = label[0]
    f1,_,_ = f1_score(pred, gt)
    avg_f1 += f1
    if is_correct:
        num_correct += 1
    print(i, is_correct, pred, label, num_correct/(i+1), avg_f1/(i+1))
em = num_correct/num_data
avg_f1=avg_f1/num_data
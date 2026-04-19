#!/usr/bin/env python3
import pathlib
from copy import deepcopy
from typing import List, Optional, Tuple, Type, TypeVar
import random

from pydantic.dataclasses import dataclass

PROMPTS_ROOT = (pathlib.Path(__file__).parent / "prompts").resolve()

T = TypeVar("T")


@dataclass(frozen=True)
class Document:
    title: str
    text: str
    date: Optional[str] = None
    id: Optional[str] = None
    score: Optional[float] = None
    hasanswer: Optional[bool] = None
    isgold: Optional[bool] = None
    original_retrieval_index: Optional[int] = None
    random_word_index: Optional[str] = None

    @classmethod
    def from_dict(cls: Type[T], data: dict) -> T:
        data = deepcopy(data)
        if not data:
            raise ValueError("Must provide data for creation of Document from dict.")
        id = data.pop("id", None)
        score = data.pop("score", None)
        # Convert score to float if it's provided.
        if score is not None:
            score = float(score)
        return cls(**dict(data, id=id, score=score))


def get_qa_prompt(
    question: str, documents: List[Document], attention_to: str, attention_level: str, \
        have_docid: bool, pos_placeholder: bool, replace_docid: bool, nonexist_idx=False, reverse_idx=False, controled_shuffle=False, use_fst=False, \
        multi_doc=False, model_name=None,
):
    if not question:
        raise ValueError(f"Provided `question` must be truthy, got: {question}")
    if not documents:
        raise ValueError(f"Provided `documents` must be truthy, got: {documents}")

    
    prompt_filename = "qa_att_default.prompt"
    with open(PROMPTS_ROOT / prompt_filename) as f:
        prompt_template = f.read().rstrip("\n")
    
    num_docs = len(documents)

    global_tokens_dict = {"Llama-2-7b-chat-hf": ['пол', 'анг', 'abgerufen'], "tulu-2-7b": ['лу', 'Í', 'пара'],
                     "Mistral-7B-Instruct-v0.1": ['React', 'Integer', 'fprintf'], "Mistral-7B-Instruct-v0.2": ['équ', 'анг', 'станов'],
                     "Meta-Llama-3-8B-Instruct": ['innitus', 'Â¯Â¯Â¯Â¯', 'paragus']}

    global_tokens = global_tokens_dict[model_name]

    if attention_to == "random":
        att_prompt = "Focus on random parts of the search results when answering."
    elif attention_to == "all":
        att_prompt = "The answer is in the search results. Use the information from the search results as the main reference."
    elif attention_to != "na":
        if attention_level == "token":
            if multi_doc:
                if num_docs==3:
                    part_str = f"documents 1, document 2 and document 3"
                elif num_docs==9:
                    parts = {'2': "documents 1, document 2 and document 3", '5': "documents 4, document 5 and document 6", '8': "documents 7, document 8 and document 9"}
                    part_str = parts[attention_to]
            else:
                part_str = f"document {attention_to}"
        elif attention_level == "position":
            part_str = f"{attention_to} part"
        elif attention_level == "search_token":
            # print(documents[int(attention_to)-1])
            part_str = f"{documents[int(attention_to)-1].random_word_index} part"
        elif attention_level == "search_token_global":
            global_tokens = ['beginning', 'midsection', 'tail']
            if num_docs == 3:
                #['noreferrer', 'образ', 'прав'] llama-2
                # 'noreferrer', 'образ', 'держа' tulu-2
                index_to_word = {"1": global_tokens[0], "2": global_tokens[1], "3": global_tokens[2]} 
            elif num_docs == 9:
                index_to_word = {"2": global_tokens[0], "5": global_tokens[1], "8": global_tokens[2]}
            part_str = f"{index_to_word[attention_to]} part"
        elif attention_level == "search_token_global_doc":
            if num_docs == 3:
                #['noreferrer', 'образ', 'прав'] llama-2
                # 'noreferrer', 'образ', 'держа' tulu-2
                index_to_word = {"1": global_tokens[0], "2": global_tokens[1], "3": global_tokens[2]} 
            elif num_docs == 9:
                index_to_word = {"2": global_tokens[0], "5": global_tokens[1], "8": global_tokens[2]}
            part_str = f"document {index_to_word[attention_to]}"
        else:
            raise ValueError(f"Invalid attention level: {attention_level}")
        
        # this is the best prompt we found, idx_9 -> the 10th prompt in ../src/utils/prompts/attention_phrase_selection.txt
        att_prompt = f" The answer is in the {part_str} of the search results. Use the information from the {part_str} of the search results as the main reference."
    else:
        att_prompt = ""

    prompt_template = prompt_template.split("\n\n{search_results}")[0] + att_prompt + "\n\n{search_results}" + prompt_template.split("\n\n{search_results}")[1]

    # Format the documents into strings
    formatted_documents = []

    index_to_word = {0: "beginning", 1: "midsection", 2: "tail"}
    if use_fst:
        index_to_word = {0: "first", 1: "second", 2: "third"}

    for document_index, document in enumerate(documents):
        if attention_level == "token":
            if have_docid:
                if nonexist_idx:
                    # not exist but still ascending
                    formatted_documents.append(f"Document [{document_index+1+num_docs}](Title: {document.title}) {document.text}")
                elif reverse_idx:
                    formatted_documents.append(f"Document [{num_docs-document_index}](Title: {document.title}) {document.text}")
                else:
                    formatted_documents.append(f"Document [{document_index+1}](Title: {document.title}) {document.text}")
            else:
                formatted_documents.append(f"(Title: {document.title}) {document.text}")
        elif attention_level == "position":
            if have_docid:
                if replace_docid:
                    if len(documents) == 9:
                        formatted_documents.append(f"{index_to_word[document_index//3]} (Title: {document.title}) {document.text}")
                    elif len(documents) == 3:
                        formatted_documents.append(f"{index_to_word[document_index]} (Title: {document.title}) {document.text}")
                elif reverse_idx:
                    if len(documents) == 9:
                        formatted_documents.append(f"{index_to_word[(num_docs-document_index-1)//3]} (Title: {document.title}) {document.text}")
                    elif len(documents) == 3:
                        formatted_documents.append(f"{index_to_word[num_docs-document_index-1]} (Title: {document.title}) {document.text}")
                elif nonexist_idx:
                    # not exist but similar to the existing ones
                    index_to_word = {0: "head", 1: "middle", 2: "end"}
                    if len(documents) == 9:
                        formatted_documents.append(f"{index_to_word[document_index//3]} (Title: {document.title}) {document.text}")
                    elif len(documents) == 3:
                        formatted_documents.append(f"{index_to_word[document_index]} (Title: {document.title}) {document.text}")
                elif controled_shuffle:
                    if num_docs == 9:
                        if document_index in [1, 4, 7]:
                            which_word = index_to_word[document_index//3]
                        else:
                            which_word = random.choice(list(index_to_word.values()))
                        formatted_documents.append(f"{which_word} (Title: {document.title}) {document.text}")
                else:
                    formatted_documents.append(f"Document [{document_index+1}](Title: {document.title}) {document.text}")
            else:
                formatted_documents.append(f"(Title: {document.title}) {document.text}")
        elif attention_level == "search_token":
            if have_docid:
                formatted_documents.append(f"{document.random_word_index} (Title: {document.title}) {document.text}")
            else:
                formatted_documents.append(f"(Title: {document.title}) {document.text}")
        elif attention_level == "search_token_global":
            # index_to_word = {0: 'noreferrer', 1: 'образ', 2: 'прав'}
            index_to_word = {0: global_tokens[0], 1: global_tokens[1], 2: global_tokens[2]}
            if have_docid:
                if len(documents) == 9:
                    if document_index in [0, 3, 6]:
                        formatted_documents.append(f"{index_to_word[document_index//3]} (Title: {document.title}) {document.text}")
                    # formatted_documents.append(f"{index_to_word[document_index//3]} (Title: {document.title}) {document.text}")
                elif len(documents) == 3:
                    formatted_documents.append(f"{index_to_word[document_index]} (Title: {document.title}) {document.text}")
            else:
                formatted_documents.append(f"(Title: {document.title}) {document.text}")
        elif attention_level == "search_token_global_doc":
            # index_to_word = {0: 'noreferrer', 1: 'образ', 2: 'прав'}
            index_to_word = {0: global_tokens[0], 1: global_tokens[1], 2: global_tokens[2]}
            if have_docid:
                if len(documents) == 9:
                    # if document_index in [0, 3, 6]:
                        # formatted_documents.append(f"Document [{index_to_word[document_index//3]}] (Title: {document.title}) {document.text}")
                    formatted_documents.append(f"Document [{index_to_word[document_index//3]}] (Title: {document.title}) {document.text}")
                elif len(documents) == 3:
                    formatted_documents.append(f"Document [{index_to_word[document_index]}] (Title: {document.title}) {document.text}")
            else:
                formatted_documents.append(f"(Title: {document.title}) {document.text}")
    if pos_placeholder:
        # split the list of documents into three parts equally
        n = len(formatted_documents)
        interval = n // 3

        # add position words to each part
        if use_fst:
            formatted_documents = ["<First>"] + formatted_documents[:interval] + ["</First>"] + ["<Second>"] + \
                formatted_documents[interval:2*interval] + ["</Second>"] + ["<Third>"] + formatted_documents[2*interval:] + ["</Third>"]
        else:
            formatted_documents = ["<Beginning>"] + formatted_documents[:interval] + ["</Beginning>"] + ["<Midsection>"] + \
                formatted_documents[interval:2*interval] + ["</Midsection>"] + ["<Tail>"] + formatted_documents[2*interval:] + ["</Tail>"]    

    # print(prompt_template.format(question=question, search_results="\n".join(formatted_documents)))
    return prompt_template.format(question=question, search_results="\n".join(formatted_documents))
    # return prompt_template.format(question=question, search_results=" ".join(formatted_documents))    


def get_closedbook_qa_prompt(question: str):
    if not question:
        raise ValueError(f"Provided `question` must be truthy, got: {question}")
    with open(PROMPTS_ROOT / "closedbook_qa.prompt") as f:
        prompt_template = f.read().rstrip("\n")

    return prompt_template.format(question=question)


def get_kv_retrieval_prompt(
    data: List[Tuple[str, str]],
    key: str,
    query_aware_contextualization: bool = False,
):
    if not data:
        raise ValueError(f"Provided `data` must be truthy, got: {data}")
    if not key:
        raise ValueError(f"Provided `key` must be truthy, got: {key}")
    if key not in [x[0] for x in data]:
        raise ValueError(f"Did not find provided `key` {key} in data {data}")
    if len(data) != len(set([x[0] for x in data])):
        raise ValueError(f"`data` has duplicate keys: {data}")
    if len(data) < 2:
        raise ValueError(f"Must have at least 2 items in data: {data}")

    if query_aware_contextualization:
        with open(PROMPTS_ROOT / "kv_retrieval_with_query_aware_contextualization.prompt") as f:
            prompt_template = f.read().rstrip("\n")
    else:
        with open(PROMPTS_ROOT / "kv_retrieval.prompt") as f:
            prompt_template = f.read().rstrip("\n")

    # Format the KV data into a string
    formatted_kv_records = ""
    for index, record in enumerate(data):
        start_character = "{" if index == 0 else " "
        data_string = f'"{record[0]}": "{record[1]}"'
        end_character = ",\n" if index != len(data) - 1 else "}"
        formatted_kv_records += start_character + data_string + end_character

    return prompt_template.format(formatted_kv_records=formatted_kv_records, key=key)

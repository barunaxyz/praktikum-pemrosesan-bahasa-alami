import os
from transformers import BertTokenizer
from config import Config

def load_bert_vocab():
    with open(Config.bert_chinese_vocab, "r", encoding="utf-8") as f:
        lines = f.readlines()
    word2idx = {}
    for index, line in enumerate(lines):
        word2idx[line.strip("\n")] = index
    return word2idx

class Tokenizer:
    def __init__(self, token_dict=None):
        self.tokenizer = BertTokenizer.from_pretrained(os.path.dirname(Config.bert_chinese_vocab))
        self._token_pad_id = self.tokenizer.pad_token_id
        self._token_cls_id = self.tokenizer.cls_token_id
        self._token_sep_id = self.tokenizer.sep_token_id
        self._token_unk_id = self.tokenizer.unk_token_id
        self._token_mask_id = self.tokenizer.mask_token_id
        self._vocab_size = self.tokenizer.vocab_size

    def encode(self, first_text, second_text=None, max_length=None, first_length=None, second_length=None):
        if second_text is None:
            encoded = self.tokenizer(first_text, max_length=max_length, padding="max_length" if max_length else False, truncation=True)
            return encoded["input_ids"], encoded["token_type_ids"]
        else:
            encoded = self.tokenizer(first_text, second_text, max_length=max_length, padding="max_length" if max_length else False, truncation=True)
            return encoded["input_ids"], encoded["token_type_ids"]

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def id_to_token(self, i):
        return self.tokenizer.convert_ids_to_tokens(i)

    def token_to_id(self, token):
        return self.tokenizer.convert_tokens_to_ids(token)

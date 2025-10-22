from abc import abstractmethod
import os, json
import pandas as pd

class PromptDataset:
    MODALITY = 'txt'
    TYPE = 'GEN'
    def __init__(self, dataset='geneval'):
        # You can override this variable to save image files to a different directory
        self.dataset_name = dataset

        data = self.load_data(dataset)

        data['index'] = [str(x) for x in data['index']]

        self.data = data
        self.post_build(dataset)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return dict(self.data.iloc[idx])

    def dump_image(self, line):
        pass
    
    # Given the dataset name, return the dataset as a pandas dataframe, can override
    def load_data(self, jsonl_path):
        jsonl_path = os.path.join('vlmeval', 'dataset', jsonl_path, 'evaluation_metadata.jsonl')

        records = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for raw in f:
                raw = raw.strip()
                obj = json.loads(raw)
                prompt = str(obj.get("prompt", ""))
                metadata = obj  # 若只需 obj["metadata"]，改为 obj.get("metadata", {})
                records.append({"prompt": prompt, "metadata": metadata})

        df = pd.DataFrame(records)
        df.insert(0, "index", range(len(df)))  # 显式 index 列（保留 DataFrame 自身索引也可）
        return df

    # Post built hook, will be called after the dataset is built, can override
    def post_build(self, dataset):
        pass

    # Given one data record, return the built prompt (a multi-modal message), can override
    def build_prompt(self, line):
        if isinstance(line, int):
            row = self.data.iloc[line]
        else:
            row = line

        question = str(row.get('prompt', ''))
        md = row.get('metadata', {})

        # 兜底：确保 metadata 可 JSON 序列化
        if isinstance(md, pd.Series):
            md = md.to_dict()
        elif isinstance(md, str):
            # 若 metadata 是字符串但携带 JSON，尽量解析；否则保留原文
            try:
                md = json.loads(md)
            except Exception:
                md = {"raw": md}

        msgs = [
            {"type": "text", "value": question},
            {"type": "metadata", "value": md},
        ]
        return msgs

    # Given the prediction file, return the evaluation results in the format of a dictionary or pandas dataframe
    @abstractmethod
    def evaluate(self, eval_file, **judge_kwargs):
        pass

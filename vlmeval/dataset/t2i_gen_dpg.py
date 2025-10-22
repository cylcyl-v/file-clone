from abc import abstractmethod
import os, json
import pandas as pd

class PromptDataset_DPG:
    MODALITY = 'txt'
    TYPE = 'GEN'

    def __init__(self, dataset='dpg_bench'):
        self.dataset_name = dataset
        data = self.load_data(dataset)
        if 'index' in data.columns:
            data['index'] = [str(x) for x in data['index']]
        else:
            data.insert(0, 'index', [str(i) for i in range(len(data))])
        self.data = data
        self.post_build(dataset)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return dict(self.data.iloc[idx])

    def dump_image(self, line):
        pass

    def load_data(self, dataset_or_dir):
        prompts_dir = None
        if isinstance(dataset_or_dir, str) and os.path.isdir(dataset_or_dir):
            prompts_dir = dataset_or_dir
        if prompts_dir is None:
            candidates = [
                os.path.join('vlmeval', 'dataset', dataset_or_dir, 'prompts'),
                os.path.join('/pfs/lichenyi/station/VLMEval', 'vlmeval', 'dataset', dataset_or_dir, 'prompts'),
                os.path.join('/pfs/lichenyi/station/VLMEval', 'vlmeval', 'dataset', "DPG", 'prompts')
            ]
            for p in candidates:
                if os.path.isdir(p):
                    prompts_dir = p
                    break
        if prompts_dir is None:
            raise FileNotFoundError(f"Cannot locate DPG prompts directory for '{dataset_or_dir}'.")

        files = sorted([f for f in os.listdir(prompts_dir) if f.lower().endswith('.txt')])
        records = []
        for fname in files:
            path = os.path.join(prompts_dir, fname)
            with open(path, 'r', encoding='utf-8') as fp:
                prompt = fp.read().strip()
            stem, _ = os.path.splitext(fname)
            records.append({
                "prompt": prompt,
                "filename": fname,        # 原始文件名，含后缀
                "stem": stem,             # 不含后缀
                "prompt_path": path,
            })
        df = pd.DataFrame(records)
        df.insert(0, "index", [str(i) for i in range(len(df))])
        return df

    def post_build(self, dataset):
        pass

    # === 关键改动：metadata 返回不带后缀的文件名 ===
    def build_prompt(self, line):
        row = self.data.iloc[line] if isinstance(line, int) else line
        question = str(row.get('prompt', ''))
        stem = row.get('stem') or os.path.splitext(str(row.get('filename', '')))[0]
        return [
            {"type": "text", "value": question},
            {"type": "metadata", "value": {"filename": str(stem)}},
        ]

    @abstractmethod
    def evaluate(self, eval_file, **judge_kwargs):
        pass

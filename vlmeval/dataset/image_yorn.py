from ..smp import *
from ..utils import *
from .image_base import ImageBaseDataset
from .utils import build_judge, DEBUG_MESSAGE

class SimpleChatJudge:
    """
    兼容 OpenAI Chat Completions 的同步判分器适配器。
    - 读取环境变量 OPENAI_API_KEY / OPENAI_API_BASE（与您下方脚本一致）
    - 提供 working() 与 chat()/ask() 接口，尽量贴近 build_judge 返回对象的用法
    """
    def __init__(self, model: str, api_url: str | None = None, api_key: str | None = None, timeout: int = 120):
        self.model = model or "gpt-4o"
        self.api_url = (api_url or os.environ.get("OPENAI_API_BASE")
                        or "https://api.openai.com/v1/chat/completions")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.timeout = timeout

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def working(self) -> bool:
        return bool(self.api_key) and bool(self.api_url)

    def chat(self, messages: list[dict], **kwargs) -> str:
        """与 OpenAI Chat Completions 对齐的调用；返回文本 content。"""
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": kwargs.pop("max_tokens", 512),
            **kwargs,
        }
        resp = requests.post(self.api_url, headers=self.headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # 有些评测工具只传字符串 prompt，这里做个兜底
    def ask(self, prompt: str, **kwargs) -> str:
        return self.chat([{"role": "system", "content": kwargs.pop("system", "You are a helpful judge.")},
                          {"role": "user", "content": prompt}], **kwargs)

# 兼容原有 gpt_key_set() 逻辑（如果你项目里已有同名函数，可略过）
def gpt_key_set() -> bool:
    return bool(os.environ.get("OPENAI_API_KEY", ""))

class ImageYORNDataset(ImageBaseDataset):

    TYPE = 'Y/N'

    DATASET_URL = {
        'MME': 'https://opencompass.openxlab.space/utils/VLMEval/MME.tsv',
        'HallusionBench': 'https://opencompass.openxlab.space/utils/VLMEval/HallusionBench.tsv',
        'POPE': 'https://opencompass.openxlab.space/utils/VLMEval/POPE.tsv',
        'AMBER': 'https://huggingface.co/datasets/yifanzhang114/AMBER_base64/resolve/main/AMBER.tsv',
        'VSR-zeroshot': (
            "https://huggingface.co/datasets/ignoreandfly/"
            "vsr_zeroshot_tsv/resolve/main/vsr_zeroshot_dataset_yn_strict.tsv"),}

    DATASET_MD5 = {
        'MME': 'b36b43c3f09801f5d368627fb92187c3',
        'HallusionBench': '0c23ac0dc9ef46832d7a24504f2a0c7c',
        'POPE': 'c12f5acb142f2ef1f85a26ba2fbe41d5',
        'AMBER': '970d94c0410916166e0a76ba75da7934',
        'VSR-zeroshot': '5ff5e49908ac1cfad35c60b92b001aeb',
    }

    def build_prompt(self, line):
        msgs = super().build_prompt(line)
        if self.dataset_name == 'AMBER':
            assert sum([x['type'] == 'text' for x in msgs]) == 1
            for item in msgs:
                if item['type'] == 'text':
                    item['value'] += '\nPlease answer yes or no.'
        return msgs

    # It returns a dataframe
    def evaluate(self, eval_file, **judge_kwargs):
        from .utils.yorn import YOrN_Extraction, YOrN_auxeval
        from .utils.yorn import default_rating, MME_rating, Hallusion_rating, POPE_rating, AMBER_rating, VSR_rating

        dataset = self.dataset_name
        data = load(eval_file)
        data['prediction'] = [str(x) for x in data['prediction']]
        storage = eval_file.replace('.xlsx', '_auxmatch.xlsx')
        tmp_file = eval_file.replace('.xlsx', '_tmp.pkl')
        nproc = judge_kwargs.pop('nproc', 4)

        if not osp.exists(storage):
            ans_map = {k: YOrN_Extraction(v) for k, v in zip(data['index'], data['prediction'])}
            if osp.exists(tmp_file):
                tmp = load(tmp_file)
                for k in tmp:
                    if ans_map[k] == 'Unknown' and tmp[k] != 'Unknown':
                        ans_map[k] = tmp[k]

            data['extracted'] = [ans_map[x] for x in data['index']]
            unknown = data[data['extracted'] == 'Unknown']

            model = judge_kwargs.get('model', 'exact_matching')
            if model == 'exact_matching':
                model = None
            elif gpt_key_set():
                model = build_judge(**judge_kwargs)
                if not model.working():
                    warnings.warn('OPENAI API is not working properly, will use exact matching for evaluation')
                    warnings.warn(DEBUG_MESSAGE)
                    model = None
            else:
                model = None
                warnings.warn('OPENAI_API_KEY is not working properly, will use exact matching for evaluation')

            if model is not None:
                lt = len(unknown)
                lines = [unknown.iloc[i] for i in range(lt)]
                tups = [(model, line) for line in lines]
                indices = list(unknown['index'])
                if len(tups):
                    res = track_progress_rich(
                        YOrN_auxeval, tups, nproc=nproc, chunksize=nproc, keys=indices, save=tmp_file)
                    for k, v in zip(indices, res):
                        ans_map[k] = v

            data['extracted'] = [ans_map[x] for x in data['index']]
            dump(data, storage)

        data = load(storage)
        if listinstr(['AMBER'], dataset):
            data['score'] = (data['answer'].str.lower() == data['extracted'].str.lower())
        else:
            data['score'] = (data['answer'] == data['extracted'])
        dump(data, storage)

        if dataset is not None and listinstr(['MME'], dataset):
            score = MME_rating(storage)
        elif dataset is not None and listinstr(['Hallusion'], dataset):
            score = Hallusion_rating(storage)
        elif dataset is not None and listinstr(['POPE'], dataset):
            score = POPE_rating(storage)
        elif dataset is not None and listinstr(['AMBER'], dataset):
            score = AMBER_rating(storage)
        elif dataset is not None and listinstr(['VSR-zeroshot'], dataset):
            score = VSR_rating(storage)
        else:
            score = default_rating(storage)

        score_tgt = eval_file.replace('.xlsx', '_score.csv')
        dump(score, score_tgt)
        return score

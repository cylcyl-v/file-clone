from huggingface_hub import snapshot_download
from datasets import load_dataset, load_from_disk
from ..smp import *
from .video_base import VideoBaseDataset
from .utils import build_judge, DEBUG_MESSAGE
import math

FAIL_MSG = 'Failed to obtain answer via API.'


def unwrap_hf_pkl(pth, suffix='.mp4'):
    base_dir = os.path.join(pth, 'video_pkl/')
    target_dir = os.path.join(pth, 'video/')
    pickle_files = [os.path.join(base_dir, file) for file in os.listdir(base_dir)]
    pickle_files.sort()

    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)
        for pickle_file in pickle_files:
            with open(pickle_file, 'rb') as file:
                video_data = pickle.load(file)
            # For each video file in the pickle file, write its contents to a new mp4 file
            for video_name, video_content in video_data.items():
                output_path = os.path.join(target_dir, f'{video_name}{suffix}')
                with open(output_path, 'wb') as output_file:
                    output_file.write(video_content)
        print('The video file has been restored and stored from the pickle file.')
    else:
        print('The video file already exists.')


class VSIBench(VideoBaseDataset):

    MD5 = 'd23c43e848d7eb13ce86b0d166a70c62'
    SYS = ''

    FRAMES_TMPL_NOSUB = """
These are the frames of a video. \
Select the best answer to the following multiple-choice question based on the video. \
Respond with only the letter (A, B, C, or D) of the correct option.
"""

    FRAMES_TMPL_SUB = """
These are the frames of a video. \
This video's subtitles are listed below:
{}
Select the best answer to the following multiple-choice question based on the video. \
Respond with only the letter (A, B, C, or D) of the correct option.
"""

    FRAMES_TMPL_CC_NOSUB = """
These are the frames of a video. \
Calculate carefully through the given pictures and questions to get the correct answer. \
Respond with only the numerical value.
"""

    TYPE = 'Video-MCQ'

    na_types = ['object_counting', 'object_size_estimation', 'room_size_estimation', 'object_abs_distance']
    mqa_type = ['object_rel_direction_hard', 'object_rel_direction_medium','object_rel_direction_easy', 
        'object_rel_distance', 'obj_appearance_order', 'route_planning']

    def __init__(self, dataset='VSIBench', use_subtitle=False, nframe=0, fps=-1):
        super().__init__(dataset=dataset, nframe=nframe, fps=fps)
        self.use_subtitle = use_subtitle
        self.dataset_name = dataset

    @classmethod
    def supported_datasets(cls):
        return ['VSIBench']

    def prepare_dataset(self, dataset_name='VSIBench', repo_id='nyu-visionx/VSI-Bench'):

        def check_integrity(pth):
            data_file = osp.join(pth, f'{dataset_name}.tsv')
            if not os.path.exists(data_file):
                return False
            if md5(data_file) != self.MD5:
                return False
            data = load(data_file)
            for video_pth in data['video_path']:
                if not osp.exists(osp.join(pth, video_pth)):
                    return False
            return True
            # target_dir1 = os.path.join(pth, 'arkitscenes')
            # target_dir2 = os.path.join(pth, 'scannet')
            # target_dir3 = os.path.join(pth, 'scannetpp')
            # if os.path.exists(target_dir1) and os.path.exists(target_dir2) and os.path.exists(target_dir3):
            #     return True
            # else:
            #     return False

        cache_path = get_cache_path(repo_id)
        if cache_path is not None and check_integrity(cache_path):
            dataset_path = cache_path
        else:
            def unzip_file(pth):
                import zipfile
                # from IPython import embed; embed(); assert False
                base_dir = pth
                arkitscenes_zip = os.path.join(pth, 'arkitscenes.zip')
                scannet_zip = os.path.join(pth, 'scannet.zip')
                scannetpp_zip = os.path.join(pth, 'scannetpp.zip')
            
                zip_files = [arkitscenes_zip, scannet_zip, scannetpp_zip]
                for zip_file in zip_files:
                    target_dir = zip_file[:-4]
                    if not os.path.exists(target_dir):
                        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
                            zip_ref.extractall(base_dir)
                    else:
                        print('The subtitle file already exists.')
            
            def generate_tsv(pth):
                data_file = osp.join(pth, f'{dataset_name}.tsv')
                data_file = pd.read_parquet(os.path.join(pth, 'test-00000-of-00001.parquet'))

                # from IPython import embed; embed()
                # assert False

                #### 去除掉计算题###############
                # data_file = data_file.dropna(subset=['options'])

                data_file = data_file.assign(index=range(len(data_file)))

                data_file['video_path'] = data_file['dataset'] + "/"+ data_file['scene_name'] + ".mp4"
                data_file['video'] = data_file['dataset'] + "/"+ data_file['scene_name']


                data_file = data_file[['id', 'dataset', 'scene_name', 'question_type', 'question',
                                        'ground_truth', 'options', 'index', 'video', 'video_path']]

                data_file.to_csv(osp.join(pth, f'{dataset_name}.tsv'), sep='\t', index=False)


            if modelscope_flag_set():
                from modelscope import dataset_snapshot_download
                dataset_path = dataset_snapshot_download(dataset_id=repo_id)
            else:
                dataset_path = snapshot_download(repo_id=repo_id, repo_type='dataset')
            
            unzip_file(dataset_path)
            generate_tsv(dataset_path)

        # data_file = load_dataset("nyu-visionx/VSI-Bench")["test"]
        data_file = osp.join(dataset_path, f'{dataset_name}.tsv')

        return dict(data_file=data_file, root=dataset_path)

     


    def save_video_frames(self, video, video_llm=False):
        vid_path = osp.join(self.data_root, video + '.mp4')
        import decord
        vid = decord.VideoReader(vid_path)
        video_info = {
            'fps': vid.get_avg_fps(),
            'n_frames': len(vid),
        }
        if self.nframe > 0 and self.fps < 0:
            step_size = len(vid) / (self.nframe + 1)
            indices = [int(i * step_size) for i in range(1, self.nframe + 1)]
            frame_paths = self.frame_paths(video)
        elif self.fps > 0:
            # not constrained by num_frames, get frames by fps
            total_duration = video_info['n_frames'] / video_info['fps']
            required_frames = int(total_duration * self.fps)
            step_size = video_info['fps'] / self.fps
            indices = [int(i * step_size) for i in range(required_frames)]
            frame_paths = self.frame_paths_fps(video, len(indices))

        flag = np.all([osp.exists(p) for p in frame_paths])

        if not flag:
            lock_path = osp.splitext(vid_path)[0] + '.lock'
            with portalocker.Lock(lock_path, 'w', timeout=30):
                if not np.all([osp.exists(p) for p in frame_paths]):
                    images = [vid[i].asnumpy() for i in indices]
                    images = [Image.fromarray(arr) for arr in images]
                    for im, pth in zip(images, frame_paths):
                        if not osp.exists(pth):
                            im.save(pth)

        # from IPython import embed; embed()
        # assert False

        return frame_paths, indices, video_info

    def build_prompt(self, line, video_llm):
        if isinstance(line, int):
            assert line < len(self)
            line = self.data.iloc[line]

        frames, indices, video_info = self.save_video_frames(line['video'], video_llm)

        if self.use_subtitle and os.path.exists(osp.join(self.data_root, line['subtitle_path'])):
            import pysubs2
            subs = pysubs2.load(osp.join(self.data_root, line['subtitle_path']), encoding='utf-8')
            subtitles = []

            for seleced_frame_id in indices:
                sub_text = ''
                cur_time = pysubs2.make_time(fps=video_info['fps'], frames=seleced_frame_id)
                for sub in subs:
                    if sub.start < cur_time and sub.end > cur_time:
                        sub_text = sub.text.replace('\\N', ' ')
                        break
                if sub_text.strip():
                    subtitles.append(sub_text)
            subtitles = '\n'.join(subtitles)
        else:
            subtitles = ''

        # message = [dict(type='text', value=self.SYS)]
        message = []
        if video_llm:
            message.append(dict(type='video', value=osp.join(self.data_root, line['video'] + '.mp4')))
        else:
            for im in frames:
                message.append(dict(type='image', value=im))

        # from IPython import embed; embed()
        # assert False
        if type(line["options"]) == str:
            text_prompt = self.FRAMES_TMPL_NOSUB if not self.use_subtitle else self.FRAMES_TMPL_SUB.format(subtitles)
            message.append(dict(type='text', value=text_prompt))
            prompt_question = line["question"]
            text_options = line["options"][2:-2].split("' '")
            prompt_question += '\n' + '\n'.join(text_options)
            # line['question'] += '\n' + '\n'.join(eval(line['candidates']))
            prompt = 'Question: {}\nAnswer: '.format(prompt_question)
            message.append(dict(type='text', value=prompt))
        else:
            text_prompt = self.FRAMES_TMPL_CC_NOSUB
            message.append(dict(type='text', value=text_prompt))
            prompt_question = line["question"]
            prompt = 'Question: {}\nAnswer: '.format(prompt_question)
            message.append(dict(type='text', value=prompt))

        return message

    # It returns a dictionary
    @classmethod
    def evaluate(self, eval_file, **judge_kwargs):
        from .utils.vsibench import calculate_MRA
        from .utils.videomme import get_dimension_rating, extract_characters_regex, extract_option


        assert eval_file.endswith('.xlsx'), 'data file should be an xlsx file'

        tmp_file = eval_file.replace('.xlsx', '_tmp.pkl')
        score_file = eval_file.replace('.xlsx', '_score.xlsx')
        rating_file = eval_file.replace('.xlsx', '_rating.xlsx')

        # from IPython import embed; embed()
        # assert False

        if not osp.exists(score_file):

            model = judge_kwargs.get('model', 'exact_matching')
            assert model in ['chatgpt-0125', 'exact_matching', 'gpt-4-0125']

            if model == 'exact_matching':
                model = None
            elif gpt_key_set():
                model = build_judge(**judge_kwargs)
                if not model.working():
                    warnings.warn('OPENAI API is not working properly, will use exact matching for evaluation')
                    warnings.warn(DEBUG_MESSAGE)
                    model = None
            else:
                warnings.warn('OPENAI_API_KEY is not set properly, will use exact matching for evaluation')
                model = None
            res = {} if not osp.exists(tmp_file) else load(tmp_file)
            res = {k: v for k, v in res.items() if FAIL_MSG not in v}


            data = load(eval_file)
            data_un = data[~pd.isna(data['prediction'])]

            cls_accs = dict()
            cls_correct_count = []
            qustion_types = data["question_type"].unique()
            for question_type in qustion_types:
                cls_anss = data.loc[data['question_type'] == question_type, 'ground_truth'].values #[0]
                cls_preds = data.loc[data['question_type'] == question_type, 'prediction'].values
                cls_indxes = data.loc[data['question_type'] == question_type, 'index'].values
                correct_count = 0
                for i in range(len(cls_indxes)):
                    idx = cls_indxes[i]
                    ans = cls_anss[i]
                    pred = cls_preds[i]
                    if question_type in self.mqa_type:
                        score = int(extract_characters_regex(pred) == ans)
                    else:
                        try:
                            pred, ans = float(pred), float(ans)
                            score = calculate_MRA(pred, ans)
                        except:
                            score = 0

                    data.loc[data['index'] == idx, 'score'] = score #int(extract_characters_regex(pred) == ans)
                    correct_count += score
                cls_correct_count.append(correct_count)
                cls_accs[question_type] = correct_count / len(cls_anss)




            # from IPython import embed; embed(); assert False

            # for idx in data['index']:
            #     from IPython import embed; embed(); assert False
            #     ans = data.loc[data['index'] == idx, 'ground_truth'].values[0]
            #     pred = str(data.loc[data['index'] == idx, 'prediction'].values[0])

            #     if extract_characters_regex(pred) == '':
            #         extract_pred = extract_option(
            #             model,
            #             data.loc[data['index'] == idx].to_dict(orient='records')[0],
            #             'Video-MME'
            #         )
            #         data.loc[data['index'] == idx, 'score'] = int(extract_pred == ans)
            #     else:
            #         data.loc[data['index'] == idx, 'score'] = int(extract_characters_regex(pred) == ans)

            # rejected = [x for x in data['score'] if x == -1]

            # print(
            #     f'Among {len(data)} questions, failed to obtain prediction for {len(data) - len(data_un)} questions, '
            #     f'failed to obtain the score for another {len(rejected)} questions. '
            #     f'Those questions will be counted as -1 score in ALL rating, and will not be counted in VALID rating.'
            # )

            dump(data, score_file)
            rating = pd.DataFrame(list(cls_accs.items()), columns=['Question_type', 'Acc'])
            # rating['Acc'] = rating['Acc'].astype(np.float64)
            dump(rating, rating_file)
            # rating.to_excel(rating_file)

        rating = load(rating_file)
        # rating = get_dimension_rating(score_file)
        # dump(rating, tgt_file)
        return rating

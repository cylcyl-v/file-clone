import webdataset as wds
from torch.utils.data import IterableDataset
from collections.abc import Iterable
import torch
import os, sys
import fcntl
import re
import random
import numpy as np
import gc
from loguru import logger
from collections import defaultdict
import copy
import datetime
import importlib
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


ENDPOINT_URL = os.environ.get("ENDPOINT_URL", "")
SYS_PATH = os.environ.get("SYS_PATH", "/pfs/users/mgq/results")

CACHE_DIR = os.path.join(SYS_PATH, 'url_cache')

VERBOSE=True



def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Base:
    def __init__(
                    self, 
                    cache_dir=CACHE_DIR,   ## for save s3 cached tar urls
                    exp_name=None,
                    dp_name=None
                 ):
        assert exp_name is not None; "Exp name cannot be None, must set an exp name!!!!"
        self.register()
        
        self.cache_dir = cache_dir
        self.exp_name = self.name_matching(exp_name)
        self.dp_name = dp_name
        if dp_name:
            self.consumed_dir = os.path.join(self.cache_dir, 'consumed_cache', self.exp_name, dp_name)
        else:
            self.consumed_dir = os.path.join(self.cache_dir, 'consumed_cache', self.exp_name)
        os.makedirs(self.cache_dir, exist_ok=True)
        os.makedirs(self.consumed_dir, exist_ok=True)
        self.epoch = self.load_latest_epoch()
        self.register_cache_path(self.epoch)
        self.consumed_tar = defaultdict(int)
        
    def register_cache_path(self, epoch):
        if epoch==0:
            self.consumed_tar_path = os.path.join(self.consumed_dir, f"consumed_tar.txt")     ## 记录哪些tar包被读取：一旦被读取就会被记录，不能保证是否消耗完
            self.failed_tar_path = os.path.join(self.consumed_dir, f"failed_tar.txt")         ## 记录没被成功读取到的tar包
            self.consumed_verbose_path = os.path.join(self.consumed_dir, f"consumed_verbose.txt")    ## 记录具体tar包每个url被消耗的信息
        else:
            self.consumed_tar_path = os.path.join(self.consumed_dir, f"consumed_tar_epoch{epoch}.txt")     ## 记录哪些tar包被读取：一旦被读取就会被记录，不能保证是否消耗完
            self.failed_tar_path = os.path.join(self.consumed_dir, f"failed_tar_epoch{epoch}.txt")         ## 记录没被成功读取到的tar包
            self.consumed_verbose_path = os.path.join(self.consumed_dir, f"consumed_verbose_epoch{epoch}.txt")    ## 记录具体tar包每个url被消耗的信息
        
    def load_latest_epoch(self):
        epoch = 0
        if os.path.exists(os.path.join(self.consumed_dir, 'latest_epoch.txt')):
            with open(f"{os.path.join(self.consumed_dir, 'latest_epoch.txt')}", 'r') as fobj:
                fcntl.flock(fobj, fcntl.LOCK_SH)
                try:
                    epoch = int(fobj.readline().strip())
                except:
                    epoch=0
                finally:
                    epoch=0
                    fcntl.flock(fobj, fcntl.LOCK_UN) 
        self.register_cache_path(epoch)
        return epoch
    
    def save_latest_epoch(self, epoch):
        latest_epoch = self.load_latest_epoch()
        if epoch > latest_epoch:
            with open(f"{os.path.join(self.consumed_dir, 'latest_epoch.txt')}", 'w') as fobj:
                fcntl.flock(fobj, fcntl.LOCK_EX)
                try:
                    fobj.write(str(epoch) + '\n')
                finally:
                    fcntl.flock(fobj, fcntl.LOCK_UN)
        else:
            epoch=latest_epoch
        self.consumed_tar = defaultdict(int)
        self.register_cache_path(epoch)
        return epoch
    
    @staticmethod
    def name_matching(exp_name):
        """
            dataserver总是会有各种原因导致失败，不能重复利用相同的exp_name
            如果exp_name是以_trialX或者.trailX结尾的（debug_trial1, debug_trial2），保存信息的时候就把这个后缀去掉，信息保存在debug下面
        """
        pattern = r'([._]+trial.*|[._]+trail.*|[.-]+clone-*|-\d{8}-\d{6})$'
        match = re.search(pattern, exp_name)
        if match:
            old_exp_name = re.sub(pattern, '', exp_name)
            logger.info(f"原始的exp_name是{exp_name}因为检测到trial或者时间戳后缀，默认是上一次实验server失败导致的重启，server端发送数据还是保存在原来的{old_exp_name}下。。。")
            
            ### hack stepelementry env-variable
            if os.getenv("KUBEBRAIN_REPLICA_NAME", None):
                os.environ["KUBEBRAIN_REPLICA_NAME"] = old_exp_name+'-'   ## stepelementry parse_rjob_or_rlaunch_worker_name 的逻辑是以‘-’分割，选择[:-1]

            return old_exp_name
        else:
            return exp_name
        
    def register(self, keys=['mp4', 'txt']):
        self.must_have_keys = keys
        


class ShardTars(IterableDataset):
    def __init__(self, tars):
        super().__init__()
        self.world_size = max(int(os.environ.get('WORLD_SIZE', 1)),  int(os.environ.get('KUBEBRAIN_REPLICA_TOTAL', 1)))
        self.rank = int(os.environ.get('RANK', 0))
        if int(torch.cuda.device_count()) == 0:  ## we use pure cpus to serve data
            self.rank = int(os.environ.get('KUBEBRAIN_REPLICA', 0))
        
        self.tars_per_rank = tars[self.rank::self.world_size]
        
    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker, num_workers = 0, 1
            
        # print(f"rank, world_size, worker, num_workers", self.rank, self.world_size, worker, num_workers)
        return iter(self.tars_per_rank[worker::num_workers])
    
    def __len__(self):
        return len(self.tars_per_rank)


class EzWds(Base, IterableDataset):
    def __init__(
                    self, 
                    urls, 
                    override=False, 
                    cache_dir=CACHE_DIR,   ## for save s3 cached tar urls
                    exp_name=None,
                    endpoint_url=ENDPOINT_URL,
                    handler = wds.warn_and_continue,
                    seed = 12345,
                    shardshuffle=100,
                    sampleshuffle=2000,
                    dp_name=None
                 ):
        super(EzWds, self).__init__(cache_dir, exp_name, dp_name=dp_name)

        self.shardshuffle = shardshuffle
        self.sampleshuffle = sampleshuffle
        
        all_tars = self.cache_filelists(urls, override)
        consumed_tars = list(set(self.load_consumed_tars(self.consumed_tar_path)))
        valid_tars = list(set(all_tars).difference(set(consumed_tars)))
        if len(valid_tars) == 0:
            valid_tars = all_tars

        self.urls = urls
        self.seed = seed
        valid_tars = sorted(valid_tars)
        random.Random(self.seed+self.epoch*1000).shuffle(valid_tars)    ## 别忘了shuffle
        
        self.valid_tars = ShardTars(valid_tars)
        
        if len(endpoint_url) > 0 and endpoint_url is not None:
            self.wrap_fn = lambda x: f"""pipe:aws --endpoint-url={endpoint_url} s3 cp {repr(x)} --cli-read-timeout 1800 --cli-connect-timeout 1800 - """    ### TODO： 不确定不设置timeout的话会不会导致僵尸进程
        else:
            self.wrap_fn = lambda x: x

        self.handler = handler
        self.sample_generator = self.get_tar_generator(self.valid_tars)
        
        if int(os.environ.get("RANK", 0)) == 0:
            logger.info(f"{exp_name}-{dp_name}: current epoch: {self.epoch}, NUM all tars: {len(all_tars)}, NUM consumed tars: {len(consumed_tars)}, NUM validad tas: {len(valid_tars)}")
        
        self.exist_keys = []
        
    def wrap_tar(self, tars):
        for x in tars:
            if x.startswith('s3:'):
                yield self.wrap_fn(x)
            else:
                yield x

    def __iter__(self):
        return self

    def __next__(self):
        try:
            data = next(self.sample_generator)
            if data is None:
                raise Exception('finished dataset')
        except Exception as err:
            self.epoch+=1
            self.epoch=self.save_latest_epoch(self.epoch)  ## 存在某些进程消耗数据较快，更新完之后以最新进程的epoch为准
            
            all_tars = self.cache_filelists(self.urls)
            random.Random(self.seed+self.epoch*1000).shuffle(all_tars)
            tars = ShardTars(all_tars)
            logger.error(f"rank: {os.environ.get('RANK', 0)} err: {err} continue...")        
            self.sample_generator = self.get_tar_generator(tars)
            data = next(self.sample_generator)
            
        return data
    
    def get_tar_generator(self, tars):
        while True:
            try:
                """ 
                    如果启动特别慢或者炸内存，可以适当调小一些这里的shardshuffle和sampleshuffle的值
                    对于256*256的图片，sample_shuffle=10000约占500G的内存，H机器总共可申请1.8T，所以这里可以改成30000
                    
                """
                with wds.WebDataset(self.wrap_tar(tars), 
                                    handler=self.handler, 
                                    nodesplitter=None,
                                    workersplitter=None,
                                    shardshuffle=min(self.shardshuffle, len(tars)),
                                    seed=self.seed,
                                    ).shuffle(self.sampleshuffle, initial=100, rng = random.Random(int(self.seed))) as dataset:
                    for data in dataset:
                        try:
                            yield data 
                        except Exception as err:
                            logger.error(f"Webdataset loading error: {err}")
                            raise Exception(f"Webdataset loading error: {err}")    
                
            except Exception as err:
                logger.error(f"Webdataset reading tars error: {err}")
                raise Exception(f"Webdataset reading tars error: {err}")

            
            self.epoch+=1
            self.epoch=self.save_latest_epoch(self.epoch)  ## 存在某些进程消耗数据较快，更新完之后以最新进程的epoch为准
            
            all_tars = self.cache_filelists(self.urls)
            random.Random(self.seed+self.epoch*1000).shuffle(all_tars)
            tars = ShardTars(all_tars)
            logger.info(f"rank: {os.environ.get('RANK', 0)} finished epoch {self.epoch}...")      
            

    def load_state_dict(self, state_dict):
        torch.set_rng_state(state_dict["rng"])

    def state_dict(self):
        return {"rng": torch.get_rng_state()}

    def cache_path(self, path):
        """Generate a cache path for the given URL."""
        os.makedirs(self.cache_dir, exist_ok=True)
        pattern = r'^s3://(.*?)/?$'

        match = re.match(pattern, path)

        if match:
            strped_path = match.group(1)
            os.makedirs(os.path.join(self.cache_dir, 'tar_list'), exist_ok=True)
            return os.path.join(self.cache_dir, 'tar_list', '_'.join(strped_path.split('/')) + '.txt')
        else:
            os.makedirs(os.path.join(self.cache_dir, 'tar_list'), exist_ok=True)
            return os.path.join(self.cache_dir, 'tar_list', 'localfile_'+'_'.join(path.split('/')) + '.txt')
            
    def cache_filelists(self, urls, override=False):
        """Cache the list of tar files from the given URLs in parallel."""
        if isinstance(urls, str):
            urls = [urls]

        all_tar_list = []

        def process_path(path):
            cache_file = self.cache_path(path)

            if os.path.exists(cache_file) and not override:
                with open(cache_file, 'r') as f_obj:
                    tar_list = [x.strip() for x in f_obj.readlines()]
            else:
                import megfile
                from tqdm import tqdm

                tar_list = []
                if path.endswith('.tar'):
                    tar_list.append(path)
                else:
                    for x in tqdm(megfile.smart_scan(path), f'Scan {path}: '):
                        if x.endswith('.tar'):
                            tar_list.append(x)

                if int(os.environ.get('RANK', 0)) == 0:
                    with open(cache_file, 'w') as f_obj:
                        f_obj.writelines([t + '\n' for t in tar_list])
                    print('Success: tar URLs are cached locally in path...')

            return tar_list

        for path in urls:
            all_tar_list.extend(process_path(path))

        return all_tar_list

    @staticmethod
    def parse_line(line):
        pattern = r"date: (.*?), rank: (.*?), url: (.*?), key: (.*?), bucket_type: (.*)"
        match = re.match(pattern, line)
        if match:
            return {
                'date': datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S"),
                'rank': match.group(2),
                'url': match.group(3),
                'key': match.group(4),
                'bucket_type': match.group(5)
            }
        return None

    def load_consumed_tars(self, consumed_path):
        tar_list = []
        if os.path.exists(consumed_path):
            with open(consumed_path, 'r') as f_obj:
                for line in f_obj.readlines():
                    tar_list.append(line.strip())
            return tar_list
        else:
            return []

    def cache_consumed_tar(self, url):
        with open(self.used_tar_path, 'a') as f_obj:
            try:
                fcntl.flock(f_obj, fcntl.LOCK_EX)
                f_obj.writelines(url + '\n')
            finally:
                fcntl.flock(f_obj, fcntl.LOCK_UN)


class EzDatapipe(EzWds):
    def __init__(
                    self, 
                    urls, 
                    override=False, 
                    cache_dir=CACHE_DIR,   ## for save s3 cached tar urls
                    exp_name='debug',
                    endpoint_url = ENDPOINT_URL,
                    handler = wds.warn_and_continue,
                    seed = 12345,
                    shardshuffle=100,
                    sampleshuffle=2000,
                    dp_name=None,
                    do_dump=True,
                    decode_fns={}   # a list of decode functions, extract information from sample bytes
                 ):
        super(EzDatapipe, self).__init__(urls, override, cache_dir, exp_name, endpoint_url, handler, seed, shardshuffle, sampleshuffle, dp_name=dp_name)
        if len(decode_fns) == 0: 
            logger.warning(f"decode_fns empty, maybe you don't want to decode!!!!")
        self.decode_fns = decode_fns
        self.do_dump = do_dump
        

    def dump_used_tar(self, sample):
        if '__url__' in sample:
            url = sample['__url__']
            self.consumed_tar[url] += 1
            if self.consumed_tar[url] == 1:
                with open(self.consumed_tar_path, 'a', encoding='utf-8') as file:
                    try:
                        fcntl.flock(file, fcntl.LOCK_EX)
                        lock_acquired = True
                        file.write(f"{url} \n")
                        file.flush()
                    except Exception as e:
                        print(f"Error: {e}")
                    finally:
                        if lock_acquired:
                            fcntl.flock(file, fcntl.LOCK_UN)

    def __next__(self):
        return next(self.get_generator())

    @staticmethod
    def check_key(key, sample):
        if isinstance(key, str):
            for real_key in sample.keys():
                if key in real_key:
                    return real_key
                
        elif isinstance(key, Iterable):
            for k in key:
                for real_key in sample.keys():
                    if k in real_key:
                        return real_key
        else:
            return None

    def get_generator(self):
        while True:
            try:
                sample = super().__next__()
                sample_keys = [k.split('.')[-1] for k in sample.keys()]
                if not ('json' in sample_keys or 'txt' in sample_keys):
                    raise Exception("至少要有json或者txt保存caption信息!!!")
                # if not ('mp4' in sample_keys or 'jpg' in sample_keys or 'webp' in sample_keys):
                #     raise Exception("至少要有mp4或者jpg或者webp才行!!!")
                data = {}
                for decode_fn, kwargs in self.decode_fns.items():
                    if isinstance(decode_fn, str):
                        try:
                            module = importlib.import_module(f'{__package__}.decode_fns')
                            decode_fn = getattr(module, decode_fn)
                        except:
                            raise Exception(f"decode_fn: {decode_fn} is not defined in f'{__package__}.decode_fns'!!")
                    assert 'key' in kwargs; 'decode_fn must in the format of fn: {"key": __}'
                    
                    k = self.check_key(kwargs['key'], sample)
                    if k is not None:
                        new_kwargs = copy.copy(kwargs)
                        new_kwargs['key'] = k
                        data.update(decode_fn(sample=sample, **new_kwargs))
                if len(data) > 0:
                    # if not any([key in data.keys() for key in self.must_have_keys]):       ## 加一个安全检查
                    #     raise Exception(f"Decode mp4/img failed...")
                    if self.do_dump:
                        self.dump_used_tar(data)
                    data['dp_name'] = self.dp_name
                    yield data
            except Exception as err:
                raise Exception(f"datapipe error: {err}")
                

class EzMultiDataset(Base, IterableDataset):
    def __init__(self, datapipes, ratios=None, print_dp=False):
        super(EzMultiDataset, self).__init__(cache_dir=datapipes[0].cache_dir, exp_name=datapipes[0].exp_name)
        self.datapipes = datapipes
        self.ratios = ratios
        self.dp_sampler = random.Random(int(datapipes[0].seed)+int(os.environ.get('RANK', 0))*1000)
        assert sum(self.ratios) == 1, "ratios must sum to 1"
        self.print_dp = print_dp

    def __next__(self):
        return next(self.get_generator())

    def __iter__(self):
        return self

    def get_generator(self):
        while True:
            try:
                selected_datapipe = self.dp_sampler.choices(self.datapipes, weights=self.ratios, k=1)[0]
                data = next(selected_datapipe)
                if len(data) > 0:
                    yield data
                else:
                    raise Exception("empty data")
            except Exception as err:
                if self.print_dp:
                    logger.error(f"multidataset err: {err}")
                continue


class BatchCollate(Base, IterableDataset):
    def __init__(self, datapipe, batch_size, collate_dp=True, verbose=VERBOSE, do_dump=True):
        super(BatchCollate, self).__init__(datapipe.cache_dir, datapipe.exp_name)
        self.collate_dp = collate_dp
        self.datapipe = datapipe
        self.batch_size = batch_size
        self.dynamic_buckets = {f: {'num': 0, 'buffer': []} for f in batch_size.keys()}
        self.verbose = verbose
        self.do_dump = do_dump
        self.generator = self.get_generator()

        self.consumed_tar = defaultdict(int)

    def __iter__(self):
        return self

    def __next__(self):
        return next(self.generator)

    def dump_state(self, sample):
        if self.verbose:
            with open(self.consumed_verbose_path, 'a', encoding='utf-8') as file:
                lock_acquired = False
                try:
                    fcntl.flock(file, fcntl.LOCK_EX)
                    lock_acquired = True
                    now = datetime.datetime.now()
                    formatted_date = now.strftime("%Y-%m-%d %H:%M:%S")
                    file.write(f"date: {formatted_date}, rank: {int(os.environ.get('RANK', 0))}, url: {sample['__url__']}, key: {sample['__key__']}, bucket_type: {sample['asp_bucket_type']} \n")
                    file.flush()
                except Exception as e:
                    print(f"Error: {e}")
                finally:
                    if lock_acquired:
                        fcntl.flock(file, fcntl.LOCK_UN)

        else:
            url = sample['__url__'] if '__url__' in sample else ''
            if not url.startswith('s3://'):
                try:
                    pattern = r'"(.*?)"'
                    matches = re.findall(pattern, url)
                    url = matches[0]
                except Exception as err:
                    logger.error(f"Extract s3 url {url} error: {err}")
                    url = f"s3://abnormal-urls/{url}"
            
            sample['__url__'] = url
            fps = sample['fps'].item() if 'fps' in sample else 1000
            sample.update({"record_timestep": datetime.datetime.now().timestamp(), 
                           "__fps__": int(fps),
                           "rank": int(os.environ.get('RANK', 0))
                           })

    def get_generator(self, ):
        for sample in self.datapipe:
            if self.do_dump:
                self.dump_state(sample)
   
            if 'asp_bucket_type' in sample:
                bucket_type = f"{sample['dp_name']}_{sample['asp_bucket_type']}" if self.collate_dp else sample['asp_bucket_type']
            else:
                bucket_type = f"{sample['dp_name']}"
                
            if bucket_type in self.dynamic_buckets:
                self.dynamic_buckets[bucket_type]['buffer'].append(sample)
                self.dynamic_buckets[bucket_type]['num'] += 1
                if bucket_type in self.batch_size and self.dynamic_buckets[bucket_type]['num'] == self.batch_size[bucket_type]:
                    yield self.collate(self.dynamic_buckets[bucket_type]['buffer'])
                    self.dynamic_buckets[bucket_type] = {'num': 0, 'buffer': []}
                    gc.collect()

    def collate(self, samples, allowed_keys=['mp4', 'txt', '__key__', '__url__', 'bucket_type', 'asp_bucket_type', 'fps', 'original_text', 'original_height', 'original_width', 'dp_name']):
        out_sample = {}
        for key, value in samples[0].items():
            if key in allowed_keys:
                if isinstance(value, torch.Tensor):
                    out_sample[key] = torch.stack([sample[key] for sample in samples], dim=0)
                elif isinstance(value, np.ndarray):
                    out_sample[key] = np.stack([sample[key] for sample in samples])
                else:
                    out_sample[key] = [sample[key] for sample in samples]
        return out_sample


class EzDataloader(torch.utils.data.DataLoader):
    def __init__(self, dataset, do_dump=True, **kwargs):
        if 'batch_size' in kwargs:
            kwargs.pop('batch_size')
        if 'collate_fn' in kwargs:
            kwargs.pop('collate_fn')
        super(EzDataloader, self).__init__(dataset, batch_size=1, collate_fn=self.collate_fn, **kwargs)

    def collate_fn(self, sample):
        sample = sample[0]
        return sample


def build_dataloader(config):
    img_urls = getattr(config, 'img_urls', [])
    vid_urls = getattr(config, 'vid_urls', [])
    txt_urls = getattr(config, 'txt_urls', [])
    img_vqa_urls = getattr(config, 'img_vqa_urls', [])
    vid_vqa_urls = getattr(config, 'vid_vqa_urls', [])
    img_vid_ratio = getattr(config, 'img_vid_ratio', None)
    ratios = getattr(config, 'ratios', None)
    batch_sizes = getattr(config, 'batch_sizes', defaultdict(lambda _: 1))
    num_workers = getattr(config, 'num_workers', 4)
    exp_name = getattr(config, 'exp_name', 'debug')
    decode_fns = getattr(config, 'decode_fns', {})
    override = getattr(config, 'override', False)
    seed = getattr(config, 'seed', 12345)
    sampleshuffle = getattr(config, 'sampleshuffle', 1000)
    shardshuffle = getattr(config, 'shardshuffle', 100)
    print_dp = getattr(config, 'print_dp', False)

    logger.info("DataPipe Config: ", config)
    
    datapipes = []
    
    for dp_name, urls in zip(['img', 'vid', 'txt', 'img_vqa', 'vid_vqa'], [img_urls, vid_urls, txt_urls, img_vqa_urls, vid_vqa_urls]):
        if urls is not None and len(urls) > 0:
            local_decode_fns = copy.copy(decode_fns)
            logger.info(f"DataPipe {dp_name} urls: {urls}")
            if 'vqa' in dp_name or 'txt' in dp_name:
                local_decode_fns["local_json_decode"]["drop_label_ratio"] = 0
            else:
                local_decode_fns["local_json_decode"]["drop_label_ratio"] = config.drop_label_ratio

            local_decode_fns["local_json_decode"]["dp_name"] = dp_name
            
            datapipes.append(
                EzDatapipe(
                            urls, 
                            decode_fns=local_decode_fns, 
                            exp_name=exp_name, 
                            dp_name=dp_name, 
                            override=override, 
                            seed=seed, 
                            shardshuffle=shardshuffle, 
                            sampleshuffle=sampleshuffle,
                            cache_dir=getattr(config, 'cache_dir', CACHE_DIR),
                            endpoint_url=getattr(config, 'endpoint_url', ENDPOINT_URL)
                        )
            )
        else:
            logger.info(f"DataPipe {dp_name} urls is None or empty list...")
        
    
    if img_vid_ratio is not None:   ## 兼容历史
        assert len(datapipes) == 2, "img_vid_ratio only works when there are two datapipe (img and vid)!!!"
        assert 0 <= img_vid_ratio <= 1, "img_vid_ratio must be between 0 and 1!!!"
        multi_datapipe = EzMultiDataset(datapipes, [img_vid_ratio, 1-img_vid_ratio], print_dp)
    elif ratios is not None:
        assert len(ratios) == len(datapipes), "ratios length must be equal to the number of datapipes!!!"
        assert all([r >= 0 for r in ratios]), "all ratios must be non-negative!!!"
        assert sum(ratios) == 1, "ratios must sum to 1!!!"
        multi_datapipe = EzMultiDataset(datapipes, ratios, print_dp)

    batched_datapipe = BatchCollate(multi_datapipe, batch_size=batch_sizes, do_dump=getattr(config, 'do_dump', False))

    dataloader = EzDataloader(batched_datapipe, num_workers=num_workers, do_dump=getattr(config, 'do_dump', False), pin_memory=True)
    return dataloader


import time


class Timer:
    def __init__(self, task):
        self.task = task
    
    def __enter__(self):
        self.start_time = time.time()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.end_time = time.time()
        self.elapsed_time = self.end_time - self.start_time
        logger.info(f"{self.task} 消耗的时间: {self.elapsed_time:.4f} s")
        

class STAT:
    def __init__(self, vis_freq=100):
        self.bucket_stat = defaultdict(int)
        self.asp_bucket_type = defaultdict(int)
        self.sample_stat = defaultdict(int)
        self.caption_drop_stat: int = 0
        self.num_samples: int = 0
        self.num_buckets: int = 0
        self.iter: int = 0

        self.vis_freq = vis_freq

    def __call__(self, sample):
        self.iter += 1
        sample_bsz = len(sample['mp4'])
        self.num_samples += sample_bsz
        self.num_buckets += 1
        if 'bucket_type' in sample:
            self.bucket_stat[sample['bucket_type'][0]] += 1
            self.sample_stat[sample['bucket_type'][0]] += sample_bsz
        if 'asp_bucket_type' in sample:
            self.asp_bucket_type[sample['asp_bucket_type'][0]] += 1
        if 'txt' in sample:
            self.caption_drop_stat += sum([len(txt)==0 for txt in sample['txt']])
        
        if self.num_buckets % self.vis_freq == 0:
            logger.info(f"""
                            {self.iter}: 
                            sample ratio: { {k: v/self.num_samples for k, v in self.sample_stat.items()} };
                            bucket ratio: { {k: v/self.num_buckets for k, v in self.bucket_stat.items()} };
                            asp_bucket ratio: { {k: v/self.num_buckets for k, v in self.asp_bucket_type.items()} }
                            caption_drop ratio: {self.caption_drop_stat/self.num_samples}
                        """)
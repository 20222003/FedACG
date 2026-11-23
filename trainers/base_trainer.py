from pathlib import Path
from typing import Callable, Dict, Tuple, Union, List, Type, Any
from argparse import Namespace
from collections import defaultdict

import torch
import torch.nn as nn
import torch.multiprocessing as mp
import tqdm
import wandb
import gc

import pickle, os
import numpy as np

import logging
logger = logging.getLogger(__name__)

import time, io, copy

from trainers.build import TRAINER_REGISTRY

from servers import Server
from clients import Client

from utils import DatasetSplit, DatasetSplitSubset, get_dataset
from utils.logging_utils import AverageMeter

from torch.utils.data import DataLoader

from utils import terminate_processes, initalize_random_seed, save_checkpoint
from omegaconf import DictConfig,OmegaConf


#from netcal.metrics import ECE
import matplotlib.pyplot as plt



@TRAINER_REGISTRY.register()
class Trainer():

    def __init__(self,
                 model: nn.Module,
                 client_type: Type,
                 server: Server,
                 evaler_type: Type,
                 datasets: Dict,
                 device: torch.device,
                 args: DictConfig,
                 multiprocessing: Dict = None,
                 **kwargs) -> None:

        self.args = args
        self.device = device
        self.model = model

        self.checkpoint_path = Path(self.args.checkpoint_path)
        mode = self.args.split.mode 
        if self.args.split.mode == 'dirichlet':
            mode += str(self.args.split.alpha)
        self.exp_path = self.checkpoint_path / self.args.dataset.name / mode / self.args.exp_name
        logger.info(f"Exp path : {self.exp_path}")

        ### training config
        trainer_args = self.args.trainer
        self.num_clients = trainer_args.num_clients
        self.participation_rate = trainer_args.participation_rate
        self.global_rounds = trainer_args.global_rounds
        self.lr = trainer_args.local_lr
        self.local_lr_decay = trainer_args.local_lr_decay


        if self.args.get('share_client_model', False) and not self.args.multiprocessing:
            # [colab-kit] 클라이언트 100개가 ResNet-18을 각각 2벌씩 들고 있으면 RAM 약 9GB가 필요하다.
            # 순차 학습에서는 매 라운드 setup()이 전역 가중치를 다시 불러오므로 모델 한 벌을 공유해도 결과가 같다.
            template = client_type(self.args, client_index=0, model=copy.deepcopy(self.model))
            self.clients: List[Client] = []
            for c in range(self.args.trainer.num_clients):
                cl = copy.copy(template)
                cl.client_index = c
                self.clients.append(cl)
        else:
            self.clients: List[Client] = [client_type(self.args, client_index=c, model=copy.deepcopy(self.model)) for c in range(self.args.trainer.num_clients)]
        self.server = server
        if self.args.server.momentum > 0 or self.args.client.get('Dyn'):
            self.server.set_momentum(self.model)

        self.datasets = datasets
        self.local_dataset_split_ids = get_dataset(self.args, self.datasets['train'], mode=self.args.split.mode)

        test_loader = DataLoader(self.datasets["test"],
                                batch_size=args.evaler.batch_size if args.evaler.batch_size > 0 else args.batch_size,
                                shuffle=False, num_workers=args.num_workers)
        eval_device = self.device if not self.args.multiprocessing else torch.device(f'cuda:{self.args.main_gpu}')
        eval_params = {
            "test_loader": test_loader,
            "device": eval_device,
            "args": args,
        }
        self.eval_params = eval_params
        self.eval_device = eval_device
        self.evaler = evaler_type(**eval_params)
        logger.info(f"Trainer: {self.__class__}, client: {client_type}, server: {server.__class__}, evaler: {evaler_type}")

        self.start_round = 0
        if self.args.get('load_model_path'):
            self.load_model()

        # [colab-kit] 세션이 끊겨도 이어 돌리기 (모델 + 서버 모멘텀 + 난수 상태)
        self.round_ckpt_path = Path(self.args.resume_ckpt) if self.args.get('resume_ckpt') else None
        self.results_csv = Path(self.args.results_csv) if self.args.get('results_csv') else None
        self._resume_if_possible()
        self._train_start_time = time.time()

        if self.args.client.get('Dyn'):
            local_g = copy.deepcopy(self.model.state_dict())
            for key in local_g.keys():
                local_g[key] = torch.zeros_like(local_g[key]).to('cpu')
            self.past_local_deltas = {net_i: copy.deepcopy(local_g) for net_i in range(self.num_clients)}


    def local_update(self, device, task_queue, result_queue):
        if self.args.multiprocessing:
            torch.cuda.set_device(device)
            initalize_random_seed(self.args)

        while True:
            task = task_queue.get()
            if task is None:
                break
            client = self.clients[task['client_idx']]

            local_dataset = DatasetSplitSubset(
                self.datasets['train'],
                idxs=self.local_dataset_split_ids[task['client_idx']],
                subset_classes=self.args.dataset.get('subset_classes'),
                )

            setup_inputs = {
                'state_dict': task['state_dict'],
                'device': device,
                'local_dataset': local_dataset,
                'local_lr': task['local_lr'],
                'global_epoch': task['global_epoch'],
                'trainer': self,
            }
            if self.args.client.get('Dyn'):
                setup_inputs['past_local_deltas'] = self.past_local_deltas
                setup_inputs['user'] = task['client_idx']
            client.setup(**setup_inputs)
            # Local Training
            local_model, local_loss_dict = client.local_train(global_epoch=task['global_epoch'])
            local_model = {k: v.detach().clone() for k, v in local_model.items()}  # [colab-kit]
            result_queue.put((local_model, local_loss_dict))
            if not self.args.multiprocessing:
                break

    def train(self) -> Dict:

        result_queue = mp.Manager().Queue()

        M = max(int(self.participation_rate * self.num_clients), 1)

        if self.args.multiprocessing:
            ngpus_per_node = torch.cuda.device_count()
            task_queues = [mp.Queue() for _ in range(M)]
            processes = [mp.get_context('spawn').Process(target=self.local_update, args=(
                i % ngpus_per_node, task_queues[i], result_queue)) for i in range(M)]

            # start all processes
            for p in processes:
                p.start()


        for epoch in range(self.start_round, self.global_rounds):
            round_start = time.time()  # [colab-kit]

            self.lr_update(epoch=epoch)

            global_state_dict = copy.deepcopy(self.model.state_dict())
            prev_model_weight = copy.deepcopy(self.model.state_dict())
            
            # Select clients
            if self.participation_rate < 1.:
                selected_client_ids = np.random.choice(range(self.num_clients), M, replace=False)
            else:
                selected_client_ids = range(len(self.clients))
            logger.info(f"Global epoch {epoch}, Selected client : {selected_client_ids}")

            current_lr = self.lr

            local_weights = defaultdict(list)
            local_loss_dicts = defaultdict(list)
            local_deltas = defaultdict(list)

            local_models = []

            # FedACG lookahead momentum
            if self.args.server.get('FedACG'):
                assert(self.args.server.momentum > 0)
                self.model= copy.deepcopy(self.server.FedACG_lookahead(copy.deepcopy(self.model)))
                global_state_dict = copy.deepcopy(self.model.state_dict())

            # Client-side
            start = time.time()
            for i, client_idx in enumerate(selected_client_ids):
                task_queue_input = {
                    'state_dict': self.model.state_dict(),
                    'client_idx': client_idx,
                    'local_lr': current_lr,
                    'global_epoch': epoch,
                }
                if self.args.multiprocessing:
                    task_queues[i].put(task_queue_input)
                else:
                    task_queue = mp.Queue()
                    task_queue.put(task_queue_input)
                    self.local_update(self.device, task_queue, result_queue)

                    local_state_dict, local_loss_dict = result_queue.get()
                    for loss_key in local_loss_dict:
                        local_loss_dicts[loss_key].append(local_loss_dict[loss_key])

                    local_models.append(local_state_dict)

                    for param_key in local_state_dict:
                        local_weights[param_key].append(local_state_dict[param_key])
                        local_deltas[param_key].append(local_state_dict[param_key] - global_state_dict[param_key])


            if self.args.multiprocessing:
                for _ in range(len(selected_client_ids)):
                    # Retrieve results from the queue
                    result = result_queue.get()
                    local_state_dict, local_loss_dict = result
                    for loss_key in local_loss_dict:
                        local_loss_dicts[loss_key].append(local_loss_dict[loss_key])

                    local_models.append(local_state_dict)

                    # If you want to save gpu memory, make sure that weights are not allocated to GPU
                    for param_key in local_state_dict:
                        local_weights[param_key].append(local_state_dict[param_key])
                        local_deltas[param_key].append(local_state_dict[param_key] - global_state_dict[param_key])

            logger.info(f"Global epoch {epoch}, Train End. Total Time: {time.time() - start:.2f}s")


            # Server-side
            updated_global_state_dict = self.server.aggregate(local_weights, local_deltas,
                                                              selected_client_ids, copy.deepcopy(global_state_dict), current_lr)
            self.model.load_state_dict(updated_global_state_dict)

            local_datasets = [DatasetSplit(self.datasets['train'], idxs=self.local_dataset_split_ids[client_id]) for client_id in selected_client_ids]

            # Logging
            wandb_dict = {loss_key: np.mean(local_loss_dicts[loss_key]) for loss_key in local_loss_dicts}
            wandb_dict['lr'] = self.lr
            
            model_device = next(self.model.parameters()).device
            is_last = (epoch + 1 == self.global_rounds)
            if self.args.eval.freq > 0 and (epoch % self.args.eval.freq == 0 or is_last):
                eval_results = self.evaluate(epoch=epoch, local_datasets=local_datasets)
                # [colab-kit] 라운드별 결과를 CSV로 남긴다 (round = 완료한 라운드 수)
                self._append_csv(epoch + 1, eval_results["acc"], wandb_dict, time.time() - round_start)

            # [colab-kit] 주기적으로 이어 돌리기용 체크포인트 저장
            ckpt_freq = self.args.get('ckpt_freq', 0)
            if self.round_ckpt_path is not None and ckpt_freq > 0 and ((epoch + 1) % ckpt_freq == 0 or is_last):
                self._save_round_ckpt(epoch)
            if self.args.get('debug_stop_round') and epoch + 1 >= self.args.debug_stop_round:
                logger.warning(f"debug_stop_round={self.args.debug_stop_round}: 강제 중단(재개 테스트용)")
                return

            if (self.args.save_freq > 0 and (epoch + 1) % self.args.save_freq == 0) or (epoch + 1 == self.args.trainer.global_rounds):
                self.save_model(epoch=epoch)

            self.wandb_log(wandb_dict, step=epoch)
            gc.collect()


        if self.args.multiprocessing:
            # Terminate Processes
            terminate_processes(task_queues, processes)

        return

    # ------------------------------------------------------------------ [colab-kit]
    def _rng_state(self):
        import random as _random
        state = {
            "numpy": np.random.get_state(),
            "python": _random.getstate(),
            "torch": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            state["cuda"] = torch.cuda.get_rng_state_all()
        return state

    def _set_rng_state(self, state):
        import random as _random
        np.random.set_state(state["numpy"])
        _random.setstate(state["python"])
        torch.set_rng_state(state["torch"])
        if torch.cuda.is_available() and "cuda" in state:
            try:
                torch.cuda.set_rng_state_all(state["cuda"])
            except Exception as e:  # GPU 종류가 바뀐 경우 등
                logger.warning(f"CUDA RNG 상태 복원 실패(무시): {e}")

    def _save_round_ckpt(self, epoch: int) -> None:
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "server_momentum": getattr(self.server, "global_momentum", None),
            "server_delta": getattr(self.server, "global_delta", None),
            "rng": self._rng_state(),
            "elapsed": time.time() - self._train_start_time + getattr(self, "_elapsed_before", 0.0),
        }
        self.round_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.round_ckpt_path.with_suffix(".tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, self.round_ckpt_path)  # 저장 도중 끊겨도 이전 체크포인트가 깨지지 않게
        logger.warning(f"[ckpt] round {epoch + 1} 저장 → {self.round_ckpt_path}")

    def _resume_if_possible(self) -> None:
        self._elapsed_before = 0.0
        if self.round_ckpt_path is None or not self.round_ckpt_path.exists():
            return
        ckpt = torch.load(self.round_ckpt_path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if ckpt.get("server_momentum") is not None and hasattr(self.server, "global_momentum"):
            self.server.global_momentum = ckpt["server_momentum"]
            self.server.global_delta = ckpt["server_delta"]
        self._set_rng_state(ckpt["rng"])
        self._elapsed_before = ckpt.get("elapsed", 0.0)
        self.start_round = ckpt["epoch"] + 1
        # 체크포인트 이후에 기록된 CSV 행은 다시 계산되므로 지운다
        if self.results_csv is not None and self.results_csv.exists():
            import csv
            with open(self.results_csv) as f:
                rows = list(csv.DictReader(f))
            keep = [r for r in rows if int(r["round"]) <= self.start_round]
            if rows:
                with open(self.results_csv, "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    w.writeheader()
                    w.writerows(keep)
        logger.warning(f"[resume] {self.round_ckpt_path} 에서 이어서 시작: round {self.start_round + 1}부터")

    def _append_csv(self, round_num: int, acc: float, log_dict: Dict, round_time: float) -> None:
        if self.results_csv is None:
            return
        import csv
        loss_vals = [v for k, v in log_dict.items() if k.startswith("loss")]
        row = {
            "round": round_num,
            "test_acc": round(float(acc), 4),
            "train_loss": round(float(loss_vals[0]), 5) if loss_vals else "",
            "lr": round(float(self.lr), 6),
            "round_time_s": round(round_time, 2),
            "elapsed_s": round(time.time() - self._train_start_time + self._elapsed_before, 1),
        }
        self.results_csv.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.results_csv.exists()
        with open(self.results_csv, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new_file:
                w.writeheader()
            w.writerow(row)
        done = round_num - self.start_round
        remain = self.global_rounds - round_num
        if done > 0:
            eta_h = (time.time() - self._train_start_time) / max(done, 1) * remain / 3600
            print(f"[progress] round {round_num}/{self.global_rounds} | acc {acc:.2f}% | 남은 예상 {eta_h:.1f}시간", flush=True)

    def lr_update(self, epoch: int) -> None:
        self.lr = self.args.trainer.local_lr * (self.local_lr_decay) ** (epoch)
        return
    

    def save_model(self, epoch: int = -1, suffix: str = '') -> None:
        
        model_path = self.exp_path / self.args.output_model_path
        if not model_path.parent.exists():
            model_path.parent.mkdir(parents=True, exist_ok=True)

        if epoch < self.args.trainer.global_rounds - 1:
            model_path = Path(f"{model_path}.e{epoch+1}")

        if suffix:
            model_path = Path(f"{model_path}.{suffix}")
        
        save_checkpoint(self.model, model_path, epoch, save_torch=True, use_breakpoint=False)      
        print(f'Saved model at {model_path}')  
        return
    

    def load_model(self) -> None:
        if self.args.get('load_model_path'):
            saved_dict = torch.load(self.args.load_model_path)
            self.model.load_state_dict(saved_dict['model_state_dict'], strict=False)
            self.start_round = saved_dict["epoch"]+1
            logger.warning(f'Load model from {self.args.load_model_path}, epoch {saved_dict["epoch"]}')
            
        return


    def wandb_log(self, log: Dict, step: int = None):
        if self.args.wandb:
            wandb.log(log, step=step)

    def validate(self, epoch: int, ) -> Dict:
        return

    def evaluate(self, epoch: int, local_datasets: List[torch.utils.data.Dataset] = None) -> Dict:

        results = self.evaler.eval(model=copy.deepcopy(self.model), epoch=epoch)
        acc = results["acc"]

        wandb_dict = {
            f"acc/{self.args.dataset.name}": acc,
            }

        logger.warning(f'[Epoch {epoch}] Test Accuracy: {acc:.2f}%')

        plt.close()
        
        self.wandb_log(wandb_dict, step=epoch)
        return {
            "acc": acc
        }
    



    
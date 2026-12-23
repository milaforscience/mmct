import logging
import os
import gc
import fcntl
import json
import hydra
from lightning import Fabric
import numpy as np
from omegaconf import DictConfig
import pandas as pd
from sklearn.model_selection import train_test_split
import torch
import wandb
import re

from mmct.data.dataset import MMCTDataset
from mmct.models.kingcrab import CrabNet
from mmct.models.model import Model
from mmct.utils.utils import build_logger, build_vocab, checkpoint_saving_enabled, configure_target_scaling, get_expt_choices, log_wandb_metrics, make_crossval_splits, rank_zero_debug, rank_zero_info, setup_logging, split_train_val, to_dict
from mmct.utils.get_compute_device import get_compute_device

# %%
def get_model(task, i, dataloaders, scaler, cfg, fabric, batch_size=None,
              transfer=None, verbose=True):
    # Get the TorchedCrabNet architecture loaded
    (train_loader, val_loader) = dataloaders
    model_name = f'{cfg["model"]["name"]}{task}_{i}'
    model = Model(CrabNet(tokens = cfg['vocab']['tokens'], **cfg["model"]["arch"], wk_n_tokens = cfg['vocab']['wk_n_tokens']),
                    fabric,
                    cfg,
                    model_name=model_name,
                  )

    # Train network starting at pretrained weights
    if transfer is not None:
        model.load_network(f'{transfer}.pth')
        model.model_name = f'{task}'

    model.set_scaler(scaler)    
    model.load_data(train_loader, 'train')
    model.load_data(val_loader, 'val')

    rank_zero_debug(f'training with batchsize {model.batch_size} '
                   f'(2**{np.log2(model.batch_size):0.3f})')

    # Set the number of epochs, decide if you want a loss curve to be plotted
    model.fit(epochs=cfg["model"]["optim"]["epochs"], losscurve=cfg["model"]["optim"]["losscurve"] or cfg["logger"]["type"] == "online")

    # Save the network (saved as f"{model_name}.pth")
    model.save_network(model_name)
    return model


def to_csv(output_df, save_name):
    # parse output and save to csv
    save_path = f'publication_predictions/{save_name}'
    os.makedirs("/".join(save_path.split("/")[:-1]), exist_ok=True)
    output_df.to_csv(save_path, index_label='Index')


def load_model(task, i, cfg, dataloader, scaler, fabric, verbose=True):
    # Load up a saved network.
    model_name = f'{cfg["model"]["name"]}{task}_{i}'
    model = Model(CrabNet(tokens = cfg['vocab']['tokens'], **cfg["model"]["arch"], wk_n_tokens = cfg['vocab']['wk_n_tokens']),
                    fabric,
                    cfg,
                    model_name=model_name
                )
    model.load_network(f'{model_name}.pth')

    model.set_scaler(scaler)
    # remove any numeric value from split string
    model.load_data(dataloader, 'test')
    return model


def get_results(model):
    output = model.predict(model.data_loader)  # predict the data saved here
    return model, output


def save_results(task, i, cfg, dataloader, scaler, split, fabric, verbose=True):
    model = load_model(task, i, cfg, dataloader, scaler, fabric, verbose=verbose)
    model, output = get_results(model)

    # Get appropriate metrics for saving to csv
    mae = np.abs(output[0] - output[1]).mean()

    # save predictions to a csv
    fname = f'{cfg["task"]["root"].split("/")[-1]}/{task}_{split}_output_cv{i}.csv'

    act, pred, formulae, uncertainty = output
    output_df = pd.DataFrame([formulae, act, pred, uncertainty]).T
    output_df.columns = ['formula', 'actual', 'predicted', 'uncertainty']
    if cfg["logger"]["type"] == "debug":
        to_csv(output_df, fname)
    else:
        log_wandb_metrics(fabric, {f"fold_{i}/{split}/predictions": wandb.Table(dataframe=output_df)})
    return model, mae

# run experiment for a specific task
def run_experiment(cfg, model_name, task, log):
    cfg = to_dict(cfg)
    cfg["task"]["name"] = task
    cfg["task"]["data_path"] = cfg["task"]["src"].replace("$root", cfg["task"]["root"])
    cfg["model"]["name"] = model_name
    cfg["logger"]["type"] = log

    enable_mod = cfg["model"]['arch'].get("enable_mod", {})
    if enable_mod and any(enable_mod.values()):
        model_name = "MMCT" if cfg['model']['arch'].get('norm', False) else "MMCT_no_norm"
        names = [model_name] + [k for k, v in enable_mod.items() if v]
        model_name = ' + '.join(names)

    if cfg['model']['arch'].get('apply_attention', False):
        name = 'attention_global_'
        if cfg['model']['arch'].get('cls_token', False):
            name += 'cls'
            name += '_use_token_no_avg' if cfg['model']['arch'].get('use_cls_token', False) else '_avg'
        else:
            name += 'wo_cls'
        model_name += f' + {name}'

    if cfg['model']['arch'].get('geo_apply_weights', False) and enable_mod.get('geo', False):
        model_name += ' + geo_weights'

    if cfg['model']['arch'].get('wk_pairwise_attn', False) and enable_mod.get('wk', False):
        model_name += ' + wk_pairwise_attn'

    if cfg['model']['arch'].get('lp_batch_norm', False) and enable_mod.get('lp', False):
        model_name += ' + lp_batch_norm'

    cfg["model"]["name"] = model_name
    cfg["logger"]["name"] = cfg["logger"].get("name") or f"{model_name}_{task}"

    if log == "debug":
        setup_logging(logging.DEBUG, force=True)
    else:
        setup_logging(force=True)

    logger_cfg = cfg["logger"]
    logger_name = logger_cfg["name"]

    save_checkpoints = checkpoint_saving_enabled(cfg)
    is_verbose = logger_cfg["type"] == "debug"

    cfg['vocab'] = build_vocab(cfg)
    
    shared_logObj = build_logger(logger_cfg, log_model=save_checkpoints, config=cfg)
    compute_device = get_compute_device(force_cpu=cfg['device']=='cpu')
    cfg['device'] = compute_device
    fabric = Fabric(loggers=shared_logObj, accelerator=compute_device)
    fabric.launch()

    rank_zero_info(f"device: {compute_device}")
    data_path = cfg["task"]["src"].replace("$root", cfg["task"]["root"])

    data =  MMCTDataset(split='train', src = data_path, 
                                vocab = cfg['vocab'], 
                                context_len = cfg['model']['arch']['context_len'],
                                scale_lp = cfg['task']['scale_lp'],
                                target= cfg['task']['target'],
                                root = cfg['task']['root'],
                                limit = cfg['limit'],
                                k =cfg['model']['arch']['k'],
    )

    trainset, valset = split_train_val(
        data,
        cfg.get("val_split_ratio", 0.2),
        cfg.get("seed", 12345),
    )
    test_data = MMCTDataset(split='test', src = data_path, 
                                vocab = cfg['vocab'], 
                                context_len = cfg['model']['arch']['context_len'],
                                scale_lp = cfg['task']['scale_lp'],
                                target= cfg['task']['target'],
                                root = cfg['task']['root'],
                                limit = cfg['limit'],
                                k =cfg['model']['arch']['k'],
    )
    n_splits = cfg["n_splits"]
    train_folds, val_folds, test_folds = make_crossval_splits(trainset, 
                                                              valset, test_data = test_data, 
                                                              folds=n_splits, 
                                                              seed=cfg.get("seed", 12345)
                                        )
    def compute_batch_size(dataset):
        batch_size = 2**round(np.log2(len(dataset))-4)
        if batch_size < 2**7:
            batch_size = 2**7

        arch = cfg["model"]["arch"]
        enable_mod = arch.get("enable_mod", {})
        if enable_mod.get("wk", False) and arch.get("wk_pairwise_attn", False):
            batch_size = min(batch_size, 2**7)
        elif batch_size > 2**12:
            batch_size = 2**12
        return batch_size
    
    def create_dataloader(data, batch_size, shuffle=True):
        return torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=shuffle, num_workers=cfg['num_workers'], pin_memory=True)    
    
    
    t_maes = []
    v_maes = []
    for i, (_train, _val, _test) in enumerate(zip(train_folds, val_folds, test_folds)):
        model_test = None
        model_val = None
        
        rank_zero_info(f'property: {task}, cv {i}')
        rank_zero_debug("Building model for fold %d", i + 1)

        train_batch_size = compute_batch_size(_train)
        val_batch_size = compute_batch_size(_val)
        test_batch_size = compute_batch_size(_test)

        scaler = configure_target_scaling(_train, _val, _test)

        train_loader = create_dataloader(_train, train_batch_size, shuffle=True)
        val_loader = create_dataloader(_val, val_batch_size, shuffle=False)
        test_loader = create_dataloader(_test, test_batch_size, shuffle=False)

        model = get_model(task, i, (train_loader, val_loader), scaler, cfg, fabric, verbose=is_verbose)
        rank_zero_debug('=====================================================')
        rank_zero_debug('calculating test mae')
        if cfg["test"]:
            model_test, t_mae = save_results(task, i,  cfg, test_loader, scaler, 'test', fabric, verbose=is_verbose)
            t_maes.append(t_mae)
            log_wandb_metrics(fabric, {f"fold_{i}/test/MAE": t_mae})

        # rank_zero_debug('calculating val mae')
        model_val, v_mae = save_results(task, i, cfg, val_loader, scaler, 'val', fabric, verbose=is_verbose)
        v_maes.append(v_mae)
        log_wandb_metrics(fabric, {f"fold_{i}/val/MAE": v_mae})

        # # Finish all work for this fold before releasing its DDP wrapper and
        # # preparing another one on the same process group.
        # fabric.barrier()
        # del model, model_test, model_val
        # gc.collect()
        # if compute_device == "cuda":
        #     torch.cuda.empty_cache()
        # fabric.barrier()

    # log_wandb_metrics(fabric, {f"avg_val_mae": float(np.mean(v_maes)), f"std_val_mae": float(np.std(v_maes))})
    if cfg["test"]:
        avg_test_mae = float(np.mean(t_maes))
        std_test_mae = float(np.std(t_maes))
        rank_zero_info(f'Average test mae: {avg_test_mae}')
        if cfg['model']['arch'].get('norm', False):
            folder_name = 'mmct_with_normalization'
        else:
            folder_name = 'mmct_wo_normalization'
        results_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), folder_name, f'{model_name}.txt')
        if fabric.is_global_zero:
            # Keep parallel task runs from overwriting each other's results.
            with open(results_path, 'a+', encoding='utf-8') as results_file:
                try:
                    fcntl.flock(results_file.fileno(), fcntl.LOCK_EX)
                    results_file.seek(0)
                    contents = results_file.read()
                    results = json.loads(contents) if contents.strip() else {}
                    results[task] = f"{avg_test_mae} ± {std_test_mae}"
                    updated_results = json.dumps(results, indent=4, ensure_ascii=False) + '\n'
                    results_file.seek(0)
                    results_file.truncate(0)
                    rank_zero_debug(f"Saving results to {results_path}: {updated_results.strip()}")
                    results_file.write(updated_results)
                except BlockingIOError:
                    rank_zero_debug(f"Could not acquire lock on {results_path}. Results may not be saved correctly.")
                finally:
                    fcntl.flock(results_file.fileno(), fcntl.LOCK_UN)
            # log file (results_path) to wandb too
            wandb.save(results_path)
        log_wandb_metrics(fabric, {f"avg_test_mae": avg_test_mae, f"std_test_mae": std_test_mae})
    rank_zero_debug('=====================================================')


@hydra.main(version_base=None, config_path="config", config_name="config")
def main(cfg: DictConfig):
    RNG_SEED = cfg["seed"]
    torch.manual_seed(RNG_SEED)
    np.random.seed(RNG_SEED)
    model, task, logger = get_expt_choices()
    run_experiment(cfg, model, task, logger)


if __name__ == "__main__":
    main()

# %%

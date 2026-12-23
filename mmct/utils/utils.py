import ast
import copy
import logging
import math
import math
import os
import gc
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

from omegaconf import DictConfig, OmegaConf
from hydra.core.hydra_config import HydraConfig
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import OrderedDict, defaultdict

import torch
from torch.optim.optimizer import Optimizer
from torch.utils.data import ConcatDataset, Dataset, DataLoader, Subset, random_split
from torch import nn


from sklearn.preprocessing import StandardScaler, Normalizer
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.fabric.utilities.rank_zero import rank_zero_only
import json
import yaml

from mmct.utils.composition import generate_features, _element_composition
from mmct.utils.tokenizer import sg_tokenizer

plt.rcParams.update({'font.size': 16})

RNG_SEED = 42
torch.manual_seed(RNG_SEED)
np.random.seed(RNG_SEED)

# %%
fig_dir = r'figures/Classics/'
data_type_torch = torch.float32
data_type_np = np.float32

LOG = logging.getLogger("crys_former")
ROOT = Path(__file__).parent.parent.parent



def _get_target_scaler(dataset: Optional[Dataset]) -> Scaler | None:
    if dataset is None:
        return None
    if isinstance(dataset, Subset):
        return _get_target_scaler(dataset.dataset)
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            return _get_target_scaler(child)
    if hasattr(dataset, "target_scaler"):
        return dataset.target_scaler
    else:
        return None


def _has_fold_column(dataset: Optional[Dataset]) -> bool:
    data = getattr(dataset, "data", None)
    columns = getattr(data, "columns", None)
    if columns is None:
        return False
    try:
        return "Fold" in columns
    except TypeError:
        return False


def _dataset_with_data_rows(dataset: Dataset, row_indices: List[int]) -> Dataset:
    clone = copy.copy(dataset)
    clone.data = dataset.data.iloc[list(row_indices)].reset_index(drop=True)
    
    return clone


def _set_target_scaler(dataset: Optional[Dataset], scaler: Optional[Scaler]) -> None:
    if dataset is None:
        return
    if isinstance(dataset, Subset):
        _set_target_scaler(dataset.dataset, scaler)
        return
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            _set_target_scaler(child, scaler)
        return
    if hasattr(dataset, "set_target_scaler"):
        dataset.set_target_scaler(scaler)


def configure_target_scaling( train_data: Dataset, val_data: Optional[Dataset] = None, test_data: Optional[Dataset] = None) -> Scaler:
    """Fit target scaling on train_data and attach it to all active splits."""
    scaler = train_data.fit_target_scaler()
    for dataset in (val_data, test_data):
        _set_target_scaler(dataset, scaler)
    return scaler


def split_train_val( trainset: Dataset, val_split_ratio: float, seed: int) -> Tuple[Dataset, Optional[Dataset]]:
    if val_split_ratio <= 0 or val_split_ratio >= 1:
        raise ValueError("val_split_ratio must be greater than 0 and less than 1")

    indices = list(range(len(trainset)))
    n_val = math.ceil(len(indices) * val_split_ratio)
    n_train = len(indices) - n_val

    data = getattr(trainset, "data", None)
    if data is not None:
        stratify = None
        if _has_fold_column(trainset):
            stratify = data["Fold"]
            n_folds = stratify.nunique(dropna=True)
            if n_val < n_folds or n_train < n_folds:
                raise ValueError(
                    "val_split_ratio creates too few train/val rows to preserve all Fold values"
                )
            if stratify.value_counts(dropna=False).min() < 2:
                raise ValueError(
                    "Cannot stratify train/val split because at least one Fold has fewer than 2 rows"
                )
            LOG.info('Using Fold column to stratify train/val split')

        train_idx, val_idx = train_test_split(
            indices,
            test_size=val_split_ratio,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )
        return (
            _dataset_with_data_rows(trainset, train_idx),
            _dataset_with_data_rows(trainset, val_idx),
        )

    try:
        LOG.info('Random splitting done here on')
        generator = torch.Generator().manual_seed(seed)
        return random_split(trainset, [n_train, n_val], generator=generator)
    except:
        raise ValueError("Unable to split trainset into train/val")



def _fold_values(dataset: Dataset) -> List[Any]:
    return sorted(dataset.data["Fold"].dropna().unique().tolist())


def _indices_for_fold(dataset: Dataset, fold: Any) -> List[int]:
    mask = dataset.data["Fold"].eq(fold)
    return [i for i, flag in enumerate(mask.tolist()) if flag]


def make_crossval_splits(
    train_data: Dataset,
    val_data: Dataset,
    folds: int,
    seed: int = 12345,
    test_data: Optional[Dataset] = None,
) -> Tuple[List[Dataset], List[Optional[Dataset]]]:
    """
    Create cross-validation splits using K-Fold.

    Args:
        train_data (Dataset): Full training dataset.
        val_data (Dataset): Validation dataset.
        folds (int): Number of folds for cross-validation.
        seed (int): Random seed for reproducibility.
        val_data (Dataset, optional): Explicit validation dataset. When it has
            a Fold column, fold k validates on val_data[Fold==k].
        test_data (Dataset, optional): When provided and its csv has a Fold
            column, activates the preprocess_mb.py protocol: fold k trains on
            train_data[Fold==k] (the official 80% from get_train_and_val_data)
            and validates on test_data[Fold==k] (the clean 20% from
            get_test_data). When None or test_data has no Fold column, falls
            back to the legacy convention where Fold==k in train_data already
            marks the holdout rows.

    Returns:
        tuple: (train_folds, val_folds), or ([train_data], [None]) if no folds used.
    """

    if folds > 1:
        train_folds, val_folds, test_folds = [], [], []
        if _has_fold_column(train_data):
            LOG.info(
                "train_data has a Fold column, using it to split train and val data"
            )
            train_fold_values = _fold_values(train_data)
            fold_values = train_fold_values[:folds]

            for fold in fold_values:
                train_idx = _indices_for_fold(train_data, fold)
                train_folds.append(_dataset_with_data_rows(train_data, train_idx))
            if _has_fold_column(val_data):
                val_fold_values = _fold_values(val_data)
                missing = [fold for fold in fold_values if fold not in val_fold_values]
                if missing:
                    raise ValueError(
                        "val_data is missing Fold value(s) required by train_data: "
                        f"{missing}"
                    )

                for fold in fold_values:
                    val_idx = _indices_for_fold(val_data, fold)
                    val_folds.append(_dataset_with_data_rows(val_data, val_idx))
            if test_data is not None and _has_fold_column(test_data):
                test_fold_values = _fold_values(test_data)
                missing = [fold for fold in fold_values if fold not in test_fold_values]
                if missing:
                    raise ValueError(
                        "test_data is missing Fold value(s) required by train_data: "
                        f"{missing}"
                    )

                for fold in fold_values:
                    test_idx = _indices_for_fold(test_data, fold)
                    test_folds.append(_dataset_with_data_rows(test_data, test_idx))
        else:
            # test data is not needed here, combine train and val and kfold on the combined data
            LOG.warning(
                "train_data has no Fold column, using KFold to split train and val data"
            )   
            splits = KFold(n_splits=folds, shuffle=True, random_state=seed)
            train_val_data = ConcatDataset([train_data, val_data])
            train_val_idx = list(range(len(train_val_data)))
            train_val_splits = [k for k in splits.split(train_val_idx)]
            assert len(train_val_splits) == folds, "KFold did not produce the expected number of splits"
            for i in range(len(train_val_splits)):
                train_split, val_split = train_val_splits[i]
                train_folds.append(_dataset_with_data_rows(train_val_data, train_split.tolist()))
                val_folds.append(_dataset_with_data_rows(train_val_data, val_split.tolist()))
        if not (len(train_folds) == len(val_folds) == folds):
            raise ValueError("train and validation folds must match folds")
        if test_data is not None:
            return (
                train_folds,
                val_folds,
                test_folds if test_folds else [test_data] * folds,
            )
        return train_folds, val_folds
    else:
        # return the whole training set if folds are 0 or 1
        if test_data is not None:
            return [[train_data], [val_data], [test_data]]
        return [[train_data], [val_data]]


# %%
def get_obj_size(obj):
    size = None
    # int32 is 32 bits = 4 bytes
    # float32 is 4 bytes
    if obj is None:
        size = 0
    if isinstance(obj, np.ndarray):
        # size = obj.itemsize * obj.size
        size = obj.nbytes
    if isinstance(obj, torch.Tensor):
        size = obj.element_size() * obj.nelement()
    if size is not None:
        # return size in Megabytes (MB)
        size = size / (1024)**2
    if isinstance(obj, list):
        size = np.sum([get_obj_size(subobj) for subobj in obj])
    return size


def clear_cache(obj=None):
    if (isinstance(obj, torch.Tensor)
        or isinstance(obj, np.ndarray)
        or isinstance(obj, list)):
        obj = 0
    elif isinstance(obj, tuple):
        for item in obj:
            clear_cache(item)
    elif obj is None:
        pass
    else:
        obj.clear()
    if obj is not None:
        del obj
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    gc.collect()


def torch_memory_debug():
    memory_allocated = torch.cuda.memory_allocated() / 1024**2
    memory_reserved = torch.cuda.memory_reserved() / 1024**2
    max_memory_allocated = torch.cuda.max_memory_allocated() / 1024**2
    print(f'\n{memory_allocated = :0.2f}')
    print(f'{memory_reserved = :0.2f}')
    print(f'{max_memory_allocated = :0.2f}')


# %%
def linear(input, weight, bias=None):
    r"""
    Applies a linear transformation to the incoming data: :math:`y = xA^T + b`.
    Adapted from PyTorch source code.
    """
    output = input.matmul(weight.t())
    if bias is not None:
        output += bias
    ret = output
    return ret


# %%
class CONSTANTS():
    def __init__(self):
        self.crab_red = '#f2636e'
        self.dense_blue = '#2c2cd5'
        self.colors = list(sns.color_palette("Set1", n_colors=7, desat=0.5))

        self.markers = ['o', 'x', 's', '^', 'D', 'P', '1', '2', '3',
                        '4',  'p', '*', 'h', 'H', '+', 'd', '|', '_']

        self.eps = ['oliynyk',
                    'jarvis',
                    'mat2vec',
                    'onehot',
                    'magpie',
                    'random_200']

        self.benchmark_props = [
            'aflow__ael_bulk_modulus_vrh',
            'aflow__ael_debye_temperature',
            'aflow__ael_shear_modulus_vrh',
            'aflow__agl_thermal_conductivity_300K',
            'aflow__agl_thermal_expansion_300K',
            'aflow__Egap',
            'aflow__energy_atom',
            'CritExam__Ed',
            'CritExam__Ef',
            'mp_bulk_modulus',
            'mp_elastic_anisotropy',
            'mp_e_hull',
            'mp_mu_b',
            'mp_shear_modulus',
            'OQMD_Bandgap',
            'OQMD_Energy_per_atom',
            'OQMD_Formation_Enthalpy',
            'OQMD_Volume_per_atom',
             ]

        self.benchmark_names = [
            'AFLOW Bulk modulus',
            'AFLOW Debye temperature',
            'AFLOW Shear modulus',
            'AFLOW Thermal conductivity',
            'AFLOW Thermal expansion',
            'AFLOW Band gap',
            'AFLOW Energy per atom',
            'Bartel Decomposition (Ed)',
            'Bartel Formation (Ef)',
            'MP Bulk modulus',
            'MP Elastic anisotropy',
            'MP Energy above convex hull',
            'MP Magnetic moment',
            'MP Shear modulus',
            'OQMD Band gap',
            'OQMD Energy per atom',
            'OQMD Formation enthalpy',
            'OQMD Volume per atom'
            ]

        self.matbench_props = [
            'castelli',
            'dielectric',
            'elasticity_log10(G_VRH)',
            'elasticity_log10(K_VRH)',
            'expt_gap',
            'expt_is_metal',
            'glass',
            'jdft2d',
            'mp_e_form',
            'mp_gap',
            'mp_is_metal',
            'phonons',
            'steels_yield',
            ]

        self.matbench_names = [
            'Castelli perovskites',
            'Refractive index',
            'Shear modulus (log10)',
            'Bulk modulus (log10)',
            'Experimental band gap',
            'Experimental metallicity',
            'Experimental glass formation',
            'DFT Exfoliation energy',
            'MP Formation energy',
            'MP Band gap',
            'MP Metallicity',
            'Phonon peak',
            'Steels yield'
            ]

        self.benchmark_names_dict = dict(zip(self.benchmark_props,
                                             self.benchmark_names))
        self.matbench_names_dict = dict(zip(self.matbench_props,
                                            self.matbench_names))

        self.mb_units_dict = {
            'castelli': 'eV/unit cell',
            'dielectric': 'unitless',
            'elasticity_log10(G_VRH)': 'log(GPa)',
            'elasticity_log10(K_VRH)': 'log(GPa)',
            'expt_gap': 'eV',
            'expt_is_metal': 'binary',
            'glass': 'binary',
            'jdft2d': 'meV/atom',
            'mp_e_form': 'eV/atom',
            'mp_gap': 'eV',
            'mp_is_metal': 'binary',
            'phonons': '$cm^{−1}$',
            'steels_yield': 'MPa',
            }

        self.bm_units_dict = {
            'aflow__ael_bulk_modulus_vrh': None,
            'aflow__ael_debye_temperature': None,
            'aflow__ael_shear_modulus_vrh': None,
            'aflow__agl_thermal_conductivity_300K': None,
            'aflow__agl_thermal_expansion_300K': None,
            'aflow__Egap': None,
            'aflow__energy_atom': None,
            'CritExam__Ed': None,
            'CritExam__Ef': None,
            'mp_bulk_modulus': None,
            'mp_elastic_anisotropy': None,
            'mp_e_hull': None,
            'mp_mu_b': None,
            'mp_shear_modulus': None,
            'OQMD_Bandgap': None,
            'OQMD_Energy_per_atom': None,
            'OQMD_Formation_Enthalpy': None,
            'OQMD_Volume_per_atom': None,
            }

        self.mp_units_dict = {'energy_atom': 'eV/atom',
                              'ael_shear_modulus_vrh': 'GPa',
                              'ael_bulk_modulus_vrh': 'GPa',
                              'ael_debye_temperature': 'K',
                              'Egap': 'eV',
                              'agl_thermal_conductivity_300K': 'W/m*K',
                              'agl_log10_thermal_expansion_300K': '1/K'}

        self.mp_sym_dict = {'energy_atom': '$E_{atom}$',
                            'ael_shear_modulus_vrh': '$G$',
                            'ael_bulk_modulus_vrh': '$B$',
                            'ael_debye_temperature': '$\\theta_D$',
                            'Egap': '$E_g$',
                            'agl_thermal_conductivity_300K': '$\\kappa$',
                            'agl_log10_thermal_expansion_300K': '$\\alpha$'}

        self.classification_list = ['mp_is_metal',
                                    'expt_is_metal',
                                    'glass']

        self.classic_models_dict = {'Ridge': 'Ridge',
                                    'SGDRegressor': 'SGD',
                                    'ExtraTreesRegressor': 'ExtraTrees',
                                    'RandomForestRegressor': 'RF',
                                    'AdaBoostRegressor': 'AdaBoost',
                                    'GradientBoostingRegressor': 'GradBoost',
                                    'KNeighborsRegressor': 'kNN',
                                    'SVR': 'SVR',
                                    'lSVR': 'lSVR'}

        self.atomic_symbols = ['None', 'H', 'He', 'Li', 'Be', 'B', 'C', 'N',
                               'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P',
                               'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc', 'Ti', 'V',
                               'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga',
                               'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y',
                               'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag',
                               'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe', 'Cs',
                               'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu',
                               'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
                               'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au',
                               'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr',
                               'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am',
                               'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr',
                               'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg',
                               'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og']

        self.idx_symbol_dict = {(i): sym for
                                i, sym in enumerate(self.atomic_symbols)}

        self.symbol_idx_dict = {sym: (i) for
                                i, sym in enumerate(self.atomic_symbols)}


# %%
def get_cbfv(path, elem_prop='oliynyk', scale=False):
    """
    Loads the compound csv file and featurizes it, then scales the features
    using StandardScaler.

    Parameters
    ----------
    path : str
        DESCRIPTION.
    elem_prop : str, optional
        DESCRIPTION. The default is 'oliynyk'.

    Returns
    -------
    X_scaled : TYPE
        DESCRIPTION.
    y : TYPE
        DESCRIPTION.
    formula : TYPE
        DESCRIPTION.

    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[''])
    if 'formula' not in df.columns.values.tolist():
        df['formula'] = df['cif_id'].str.split('_ICSD').str[0]
    # elem_prop = 'mat2vec'
    # elem_prop = 'oliynyk'
    mini = False
    # mini = True
    X, y, formula, skipped = generate_features(df, elem_prop, mini=mini)
    if scale:
        # scale each column of data to have a mean of 0 and a variance of 1
        scaler = StandardScaler()
        # normalize each row in the data
        normalizer = Normalizer()

        X_scaled = scaler.fit_transform(X)
        X_scaled = pd.DataFrame(normalizer.fit_transform(X_scaled),
                                columns=X.columns.values,
                                index=X.index.values)

        return X_scaled, y, formula, skipped
    else:
        return X, y, formula, skipped

# %%
def BCEWithLogitsLoss(output, log_std, target):
    loss = nn.functional.binary_cross_entropy_with_logits(output, target)
    return loss


def RobustL1(output, log_std, target):
    """
    Robust L1 loss using a lorentzian prior. Allows for estimation
    of an aleatoric uncertainty.
    """
    absolute = torch.abs(output - target)
    loss = np.sqrt(2.0) * absolute * torch.exp(-log_std) + log_std
    return torch.mean(loss)


def RobustL2(output, log_std, target):
    """
    Robust L2 loss using a gaussian prior. Allows for estimation
    of an aleatoric uncertainty.
    """
    squared = torch.pow(output - target, 2.0)
    loss = 0.5 * squared * torch.exp(-2.0 * log_std) + log_std
    return torch.mean(loss)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters()if p.requires_grad)


# %%
class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.float):
            return float(obj)
        return json.JSONEncoder.default(self, obj)

def count_gs_param_combinations(d):
    cnt_dict = OrderedDict({})
    # array = []
    if (isinstance(d, (list))
        and not isinstance(d, (bool))):
        return len(d), cnt_dict
    elif (isinstance(d, (int, float, complex))
          and not isinstance(d, (bool))):
        return 1, cnt_dict
    elif (isinstance(d, (bool))
          or isinstance(d, (str))):
        return 1, cnt_dict
    elif d is None:
        return 1, cnt_dict
    elif isinstance(d, (dict, OrderedDict)):
        keys = d.keys()
        for k in keys:
            array = []
            subd = d[k]
            array.append(count_gs_param_combinations(subd)[0])
            cnt = np.prod(array)
            cnt_dict[k] = cnt
        return np.prod(list(cnt_dict.values())), cnt_dict
    return cnt, cnt_dict


# # %%
# class Scaler():
#     def __init__(self, data):
#         self.data = torch.as_tensor(data)
#         self.mean = torch.mean(self.data)
#         self.std = torch.std(self.data)

#     def scale(self, data):
#         data = torch.as_tensor(data)
#         mean = self.mean.to(device=data.device, dtype=data.dtype)
#         std = self.std.to(device=data.device, dtype=data.dtype)
#         data_scaled = (data - mean) / std
#         return data_scaled

#     def unscale(self, data_scaled):
#         data_scaled = torch.as_tensor(data_scaled)
#         mean = self.mean.to(device=data_scaled.device, dtype=data_scaled.dtype)
#         std = self.std.to(device=data_scaled.device, dtype=data_scaled.dtype)
#         data = data_scaled * std + mean
#         return data

#     def state_dict(self):
#         return {'mean': self.mean,
#                 'std': self.std}

#     def load_state_dict(self, state_dict):
#         self.mean = state_dict['mean']
#         self.std = state_dict['std']


class DummyScaler():
    def __init__(self, data):
        self.data = torch.as_tensor(data)
        self.mean = torch.mean(self.data)
        self.std = torch.std(self.data)

    def scale(self, data):
        return torch.as_tensor(data)

    def unscale(self, data_scaled):
        return torch.as_tensor(data_scaled)

    def state_dict(self):
        return {'mean': self.mean,
                'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


# %%
class EDMDataset(Dataset):
    """
    Get X and y from EDM dataset.
    """

    def __init__(self, dataset, n_comp, scale_lp={}, data_path=''):
        self.data = dataset
        self.n_comp = n_comp
        if scale_lp:
            self.scale = {}
            self.scale["mean"] = torch.load(
                Path(data_path) / "x.mean", map_location="cpu"
            )
            self.scale["std"] = torch.load(
                Path(data_path) / "x.std", map_location="cpu"
            )
        else:
            self.scale = {}
        
        self.X = np.array(self.data[0])
        self.y = np.array(self.data[1])
        self.formula = np.array(self.data[2])
        self.sg_list = np.array(self.data[3])
        self.lp = np.array(self.data[4])

        self.shape = [(self.X.shape), (self.y.shape), (self.formula.shape), (self.sg_list.shape), (self.lp.shape)]

    def __str__(self):
        string = f'EDMDataset with X.shape {self.X.shape}'
        return string

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        X = self.X[idx, :, :]
        y = self.y[idx]
        formula = self.formula[idx]
        sg = self.sg_list[idx]
        lp = self.lp[idx]

        X = torch.as_tensor(X, dtype=data_type_torch)
        y = torch.as_tensor(y, dtype=data_type_torch)
        sg = torch.as_tensor(sg, dtype=data_type_torch)
        lp = torch.as_tensor(lp, dtype=data_type_torch)
        if self.scale:
            lp = (lp - self.scale["mean"]) / self.scale["std"]

        return (X, y, formula, sg, lp)


def get_edm(path, elem_prop='mat2vec', n_elements='infer',
            inference=False, verbose=True, drop_unary=True,
            scale=True, tokens={}):
    """
    Build a element descriptor matrix.

    Parameters
    ----------
    path : str
        DESCRIPTION.
    elem_prop : str, optional
        DESCRIPTION. The default is 'oliynyk'.

    Returns
    -------
    X_scaled : TYPE
        DESCRIPTION.
    y : TYPE
        DESCRIPTION.
    formula : TYPE
        DESCRIPTION.

    """
    all_symbols = ['H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na',
                   'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca', 'Sc',
                   'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga',
                   'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr', 'Nb',
                   'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb',
                   'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm',
                   'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu',
                   'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl',
                   'Pb', 'Bi', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa',
                   'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md',
                   'No', 'Lr', 'Rf', 'Db', 'Sg', 'Bh', 'Hs', 'Mt', 'Ds', 'Rg',
                   'Cn', 'Nh', 'Fl', 'Mc', 'Lv', 'Ts', 'Og']

    # path can either be string to csv or a dataframe with data already
    if isinstance(path, str):
        df = pd.read_csv(path, keep_default_na=False, na_values=[''])
    else:
        df = path
    
    if 'formula' not in df.columns.values.tolist():
        df['formula'] = df['cif_id'].str.split('_ICSD').str[0]

    df['count'] = [len(_element_composition(form)) for form in df['formula']]
    if drop_unary:
        df = df[df['count'] != 1]  # drop pure elements
    if not inference:
        df = df.groupby(by='formula').mean().reset_index()  # mean of duplicates

    list_ohm = [OrderedDict(_element_composition(form))
                for form in df['formula']]
    list_ohm = [OrderedDict(sorted(mat.items(), key=lambda x:-x[1]))
                for mat in list_ohm]

    y = df['target'].values.astype(data_type_np)
    formula = df['formula'].values
    # apply sg_vocab function in tokenizer to the column for Space Group and return the series similar to formula vectorize the operation
    sg_list = df['Space Group'].apply(lambda x: sg_tokenizer(int(x), tokens['sg']))

    lp = df[['a', 'b', 'c', 'alpha', 'beta', 'gamma']].values

    if n_elements == 'infer':
        # cap maximum elements at 16, and then infer n_elements
        n_elements = 16

    edm_array = np.zeros(shape=(len(list_ohm),
                                n_elements,
                                len(all_symbols)+1),
                         dtype=data_type_np)
    elem_num = np.zeros(shape=(len(list_ohm), n_elements), dtype=data_type_np)
    elem_frac = np.zeros(shape=(len(list_ohm), n_elements), dtype=data_type_np)
    for i, comp in enumerate(tqdm(list_ohm,
                                  desc="Generating EDM",
                                  unit="formulae",
                                  disable=not verbose)):
        for j, (elem, count) in enumerate(list_ohm[i].items()):
            if j == n_elements:
                # Truncate EDM representation to n_elements
                break
            try:
                edm_array[i, j, all_symbols.index(elem) + 1] = count
                elem_num[i, j] = all_symbols.index(elem) + 1
            except ValueError:
                print(f'skipping composition {comp}')

    if scale:
        # Normalize element fractions within the compound
        for i in range(edm_array.shape[0]):
            frac = (edm_array[i, :, :].sum(axis=-1)
                    / (edm_array[i, :, :].sum(axis=-1)).sum())
            elem_frac[i, :] = frac
    else:
        # Do not normalize element fractions, even for single-element compounds
        for i in range(edm_array.shape[0]):
            frac = edm_array[i, :, :].sum(axis=-1)
            elem_frac[i, :] = frac

    if n_elements == 16:
        n_elements = np.max(np.sum(elem_frac > 0, axis=1, keepdims=True))
        elem_num = elem_num[:, :n_elements]
        elem_frac = elem_frac[:, :n_elements]

    elem_num = elem_num.reshape(elem_num.shape[0], elem_num.shape[1], 1)
    elem_frac = elem_frac.reshape(elem_frac.shape[0], elem_frac.shape[1], 1)
    out = np.concatenate((elem_num, elem_frac), axis=1)

    return out, y, formula, sg_list, lp


# %%
class Scaler():
    def __init__(self, data):
        self.data = torch.as_tensor(data)
        self.mean = torch.mean(self.data)
        self.std = torch.std(self.data)

    def scale(self, data):
        data = torch.as_tensor(data)
        mean = self.mean.to(device=data.device, dtype=data.dtype)
        std = self.std.to(device=data.device, dtype=data.dtype)
        data_scaled = (data - mean) / std
        return data_scaled

    def unscale(self, data_scaled):
        data_scaled = torch.as_tensor(data_scaled)
        mean = self.mean.to(device=data_scaled.device, dtype=data_scaled.dtype)
        std = self.std.to(device=data_scaled.device, dtype=data_scaled.dtype)
        data = data_scaled * std + mean
        return data

    def state_dict(self):
        return {'mean': self.mean,
                'std': self.std}

    def load_state_dict(self, state_dict):
        self.mean = state_dict['mean']
        self.std = state_dict['std']


# # %%
# class Scaler():
#     def __init__(self, data):
#         self.data = torch.as_tensor(data)
#         self.mean = torch.mean(self.data)
#         self.std = torch.std(self.data)

#     def scale(self, data):
#         data = torch.as_tensor(data)
#         mean = self.mean.to(device=data.device, dtype=data.dtype)
#         std = self.std.to(device=data.device, dtype=data.dtype)
#         data_scaled = (data - mean) / std
#         return data_scaled

#     def unscale(self, data_scaled):
#         data_scaled = torch.as_tensor(data_scaled)
#         mean = self.mean.to(device=data_scaled.device, dtype=data_scaled.dtype)
#         std = self.std.to(device=data_scaled.device, dtype=data_scaled.dtype)
#         data = data_scaled * std + mean
#         return data

#     def state_dict(self):
#         return {'mean': self.mean,
#                 'std': self.std}

#     def load_state_dict(self, state_dict):
#         self.mean = state_dict['mean']
#         self.std = state_dict['std']

def setup_logging(level: int = logging.INFO, force: bool = False) -> None:
    """Configure the Python logging system for this project."""
    if force or not logging.root.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            handlers=[logging.StreamHandler(sys.stdout)],
            force=force,
        )
    LOG.setLevel(level)


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a project logger, optionally namespaced under mmct."""
    if name:
        return logging.getLogger(f"mmct.{name}")
    return LOG


def build_logger(
    log_cfg: Dict,
    experiment = None,
    log_model: bool = False,
    **kwargs
) -> Union[WandbLogger, CSVLogger]:
    """
    Instantiate the appropriate logger (WandbLogger or CSVLogger) based on config.

    Args:
        log_cfg (dict): Logger configuration containing type, name, project, user, etc.
        experiment: Existing wandb.Run to attach to. When provided, the returned
            WandbLogger is a fresh wrapper around that same run.

    Returns:
        WandbLogger or CSVLogger: Logger object for use in PyTorch Lightning.
    """
    name = log_cfg.get("name", None)
    if log_cfg["type"] == "online":
        logObj = WandbLogger(
            project=log_cfg["project"],
            group=log_cfg["group"],
            name=name,
            entity=log_cfg["user"],
            save_dir=log_cfg["results"],
            experiment=experiment,
            log_model="all" if log_model else False,
            **kwargs
        )
    elif log_cfg["type"] == "debug":
        logObj = CSVLogger(log_cfg["results"], name=name)
    else:
        raise ValueError(f"{log_cfg['type']} logger not available")

    return logObj


@rank_zero_only
def rank_zero_info(*args, **kwargs):
    LOG.info(*args, **kwargs)


@rank_zero_only
def rank_zero_debug(*args, **kwargs):
    LOG.debug(*args, **kwargs)


@rank_zero_only
def log_wandb_metrics(log_target, metrics: dict, step: Optional[int] = None):
    if log_target is None:
        return
    elif hasattr(log_target, "experiment") and hasattr(log_target.experiment, "log"):
        log_target.experiment.log(metrics, step=step)
    else:
        log_target.log_dict(metrics, step=step)


def checkpoint_saving_enabled(cfg: DictConfig) -> bool:
    """Return whether this run should create Lightning checkpoints."""
    return bool(cfg.get("save_model", False)) and not bool(cfg.get("test", False))



# %%
class Lamb(Optimizer):
    r"""Implements Lamb algorithm.
    It has been proposed in `Large Batch Optimization for Deep Learning:
        Training BERT in 76 minutes`_.
    Arguments:
        params (iterable): iterable of parameters to optimize or dicts defining
            parameter groups
        lr (float, optional): learning rate (default: 1e-3)
        betas (Tuple[float, float], optional): coefficients used for computing
            running averages of gradient and its square (default: (0.9, 0.999))
        eps (float, optional): term added to the denominator to improve
            numerical stability (default: 1e-8)
        weight_decay (float, optional): weight decay (L2 penalty) (default: 0)
        adam (bool, optional): always use trust ratio = 1, which turns this
            into Adam. Useful for comparison purposes.
        _Large Batch Optimization for Deep Learning: Training BERT in 76
            minutes:
        https://arxiv.org/abs/1904.00962
    """

    def __init__(self,
                 params,
                 lr=1e-3,
                 betas=(0.9, 0.999),
                 eps=1e-6,
                 weight_decay=0,
                 adam=False,
                 min_trust=None):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= eps:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if min_trust and not 0.0 <= min_trust < 1.0:
            raise ValueError(f"Minimum trust range from 0 to 1: {min_trust}")
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        self.adam = adam
        self.min_trust = min_trust
        super(Lamb, self).__init__(params, defaults)

    def step(self, closure=None):
        """Performs a single optimization step.
        Arguments:
            closure (callable, optional): A closure that reevaluates the model
                and returns the loss.
        """
        loss = None
        if closure is not None:
            loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.data
                if grad.is_sparse:
                    err_msg = "Lamb does not support sparse gradients, " + \
                        "consider SparseAdam instad."
                    raise RuntimeError(err_msg)

                state = self.state[p]

                # State initialization
                if len(state) == 0:
                    state["step"] = 0
                    # Exponential moving average of gradient values
                    state["exp_avg"] = torch.zeros_like(p.data)
                    # Exponential moving average of squared gradient values
                    state["exp_avg_sq"] = torch.zeros_like(p.data)

                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                beta1, beta2 = group["betas"]

                state["step"] += 1

                # Decay the first and second moment running average coefficient
                # m_t
                exp_avg.mul_(beta1).add_((1 - beta1) * grad)
                # v_t
                # exp_avg_sq.mul_(beta2).addcmul_((1 - beta2) * grad *
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=(1 - beta2))

                # Paper v3 does not use debiasing.
                # bias_correction1 = 1 - beta1 ** state['step']
                # bias_correction2 = 1 - beta2 ** state['step']
                # Apply bias to lr to avoid broadcast.
                step_size = group[
                    "lr"
                ]  # * math.sqrt(bias_correction2) / bias_correction1

                weight_norm = p.data.pow(2).sum().sqrt().clamp(0, 10)

                adam_step = exp_avg / exp_avg_sq.sqrt().add(group["eps"])
                if group["weight_decay"] != 0:
                    adam_step.add_(group["weight_decay"], p.data)

                adam_norm = adam_step.pow(2).sum().sqrt()
                if weight_norm == 0 or adam_norm == 0:
                    trust_ratio = 1
                else:
                    trust_ratio = weight_norm / adam_norm
                if self.min_trust:
                    trust_ratio = max(trust_ratio, self.min_trust)
                state["weight_norm"] = weight_norm
                state["adam_norm"] = adam_norm
                state["trust_ratio"] = trust_ratio
                if self.adam:
                    trust_ratio = 1

                p.data.add_(-step_size * trust_ratio * adam_step)

        return loss


class Lookahead(Optimizer):
    def __init__(self, base_optimizer, alpha=0.5, k=6):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"Invalid slow update rate: {alpha}")
        if not 1 <= k:
            raise ValueError(f"Invalid lookahead steps: {k}")
        defaults = dict(lookahead_alpha=alpha, lookahead_k=k, lookahead_step=0)
        super(Lookahead, self).__init__(base_optimizer.param_groups, defaults)
        self.base_optimizer = base_optimizer
        self.param_groups = self.base_optimizer.param_groups
        self.defaults = base_optimizer.defaults
        self.defaults.update(defaults)
        self.state = defaultdict(dict)
        # manually add our defaults to the param groups
        for name, default in defaults.items():
            for group in self.param_groups:
                group.setdefault(name, default)

    def update_slow(self, group):
        for fast_p in group["params"]:
            if fast_p.grad is None:
                continue
            param_state = self.state[fast_p]
            if "slow_buffer" not in param_state:
                param_state["slow_buffer"] = torch.empty_like(fast_p.data)
                param_state["slow_buffer"].copy_(fast_p.data)
            slow = param_state["slow_buffer"]
            slow.add_(group["lookahead_alpha"] * (fast_p.data - slow))
            fast_p.data.copy_(slow)

    def sync_lookahead(self):
        for group in self.param_groups:
            self.update_slow(group)

    def step(self, closure=None):
        # assert id(self.param_groups) == id(self.base_optimizer.param_groups)
        loss = self.base_optimizer.step(closure)
        for group in self.param_groups:
            group["lookahead_step"] += 1
            if group["lookahead_step"] % group["lookahead_k"] == 0:
                self.update_slow(group)
        return loss

    def state_dict(self):
        fast_state_dict = self.base_optimizer.state_dict()
        slow_state = {
            (id(k) if isinstance(k, torch.Tensor) else k): v
            for k, v in self.state.items()
        }
        fast_state = fast_state_dict["state"]
        param_groups = fast_state_dict["param_groups"]
        return {
            "state": fast_state,
            "slow_state": slow_state,
            "param_groups": param_groups,
        }

    def load_state_dict(self, state_dict):
        fast_state_dict = {
            "state": state_dict["state"],
            "param_groups": state_dict["param_groups"],
        }
        self.base_optimizer.load_state_dict(fast_state_dict)

        # We want to restore the slow state, but share param_groups reference
        # with base_optimizer. This is a bit redundant but least code
        slow_state_new = False
        if "slow_state" not in state_dict:
            print("Loading state_dict from optimizer without Lookahead applied.")
            state_dict["slow_state"] = defaultdict(dict)
            slow_state_new = True
        slow_state_dict = {
            "state": state_dict["slow_state"],
            "param_groups": state_dict[
                "param_groups"
            ],  # this is pointless but saves code
        }
        super(Lookahead, self).load_state_dict(slow_state_dict)
        self.param_groups = (
            self.base_optimizer.param_groups
        )  # make both ref same container
        if slow_state_new:
            # reapply defaults to catch missing lookahead specific ones
            for name, default in self.defaults.items():
                for group in self.param_groups:
                    group.setdefault(name, default)


def get_expt_choices():
    """
    Retrieve experiment configuration choices from Hydra.

    Returns:
        Tuple[str, str, str, str]: Model, task, vocab, and logger choices.
    """
    hydra_cfg = HydraConfig.get()
    hydra_cfg = OmegaConf.to_container(hydra_cfg.runtime.choices)

    return (
        hydra_cfg["model"],
        hydra_cfg["task"],
        hydra_cfg["logger"]
    )

def to_dict(cfg: Any) -> DictConfig:
    """Convert a Hydra config to a plain Python dict."""
    if isinstance(cfg, DictConfig):
        cfg = OmegaConf.to_container(cfg, resolve=True)
    return cfg


def load_vocab(vocab: Dict[str, Any]) -> Dict[str, Any]:
    """
    Process vocabulary configuration for a specific model by assigning token indices.

    Args:
        vocab (dict): Configuration dictionary containing 'name' and 'tokens'.
        model_name (str): name/version of model to load vocab for

    Returns:
        dict: Updated vocabulary dictionary with index mappings.
    """
    components = vocab["tokens"]
    tokens = {}
    for c in components:
        vocab_path = ROOT / "config" / "vocab" / f"{c}_vocab.yaml"
        tmp = yaml.safe_load(open(vocab_path, "r"))
        tokens[c] = {t: i for i, t in enumerate(tmp["tokens"])}
    vocab["tokens"] = tokens
    return vocab



def build_vocab(cfg: Dict[str, Any] | DictConfig) -> Dict[str, Any]:
    """Load and normalize vocab settings for runtime construction."""
    if isinstance(cfg, DictConfig):
        cfg = to_dict(cfg)
    cfg["vocab"] = load_vocab(cfg["vocab"])
    return cfg["vocab"]



def sort_batched(idx, mat):

    order = torch.argsort(idx, dim=1)
    idx_sorted = torch.gather(idx, dim=1, index=order)
    mat_order = order.unsqueeze(-1).expand(-1, -1, mat.size(-1))
    mat_sorted = torch.gather(mat, dim=1, index=mat_order)

    return idx_sorted, mat_sorted


def parse_cached_geometry_value(value):
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and stripped[0] in "[({":
            try:
                return ast.literal_eval(stripped)
            except (SyntaxError, ValueError):
                return value
    return value


def normalize_cached_pdd(value):
    value = parse_cached_geometry_value(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        return np.stack([np.asarray(row, dtype=np.float32) for row in value])
    try:
        array = np.asarray(value, dtype=np.float32)
    except ValueError:
        array = np.stack([np.asarray(row, dtype=np.float32) for row in value])
    if array.ndim != 2:
        raise ValueError(f"Expected cached PDD to be 2D, got shape {array.shape}")
    return array


def normalize_cached_geo_tokens(value):
    value = parse_cached_geometry_value(value)
    return [int(token) for token in value]


# class Scaler:
#     """Standardize regression targets and invert predictions back to real units."""

#     def __init__(self, data=None, mean=None, std=None, eps: float = 1e-12):
#         self.eps = eps
#         if data is not None:
#             self.fit(data)
#         elif mean is not None and std is not None:
#             self.mean = torch.as_tensor(mean, dtype=torch.float32)
#             self.std = self._safe_std(torch.as_tensor(std, dtype=torch.float32))
#         else:
#             raise ValueError("Scaler requires either data or mean/std values")

#     def _as_float_tensor(self, data):
#         return torch.as_tensor(data, dtype=torch.float32)

#     def _safe_std(self, std):
#         std = torch.as_tensor(std, dtype=torch.float32)
#         if not torch.isfinite(std).all() or torch.any(torch.abs(std) < self.eps):
#             return torch.ones_like(std)
#         return std

#     def _stat_like(self, stat, data):
#         return stat.to(device=data.device, dtype=data.dtype)

#     def fit(self, data):
#         data = self._as_float_tensor(data)
#         self.mean = torch.mean(data)
#         self.std = self._safe_std(torch.std(data, unbiased=False))
#         return self

#     def scale(self, data):
#         data = self._as_float_tensor(data)
#         mean = self._stat_like(self.mean, data)
#         std = self._stat_like(self.std, data)
#         data_scaled = (data - mean) / std
#         return data_scaled

#     def unscale(self, data_scaled):
#         data_scaled = self._as_float_tensor(data_scaled)
#         mean = self._stat_like(self.mean, data_scaled)
#         std = self._stat_like(self.std, data_scaled)
#         data = data_scaled * std + mean
#         return data

#     def state_dict(self):
#         return {"mean": self.mean, "std": self.std}

#     def load_state_dict(self, state_dict):
#         self.mean = torch.as_tensor(state_dict["mean"], dtype=torch.float32)
#         self.std = self._safe_std(
#             torch.as_tensor(state_dict["std"], dtype=torch.float32)
#         )
#         return self

# %%
if __name__ == '__main__':
    os.makedirs(fig_dir, exist_ok=True)

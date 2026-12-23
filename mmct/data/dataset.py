import logging
from pathlib import Path
import random
import subprocess
import sys
from typing import Any, Dict, List, Optional, overload
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from mmct.utils.utils import normalize_cached_geo_tokens, normalize_cached_pdd, rank_zero_debug, rank_zero_info, Scaler, ROOT
from mmct.utils.tokenizer import tokenizer


GEOMETRY_COLUMNS = ("pdd", "geo_tokens")

LOGGER = logging.getLogger("crys_former")

class EDM_CsvLoader():
    """
    Parameters
    ----------
    csv_data: str
        name of csv file containing cif and properties
    csv_val: str
        name of csv file containing cif and properties
    val_frac: float, optional (default=0.75)
        train/val ratio if val_file not given
    batch_size: float, optional (default=64)
        Step size for the Gaussian filter
    random_state: int, optional (default=123)
        Random seed for sampling the dataset. Only used if validation data is
        not given.
    shuffle: bool (default=True)
        Whether to shuffle the datasets or not
    """

    def __init__(self, split, cfg, num_workers=1, 
                 random_state=0, shuffle=True,
                 pin_memory=True,
                 verbose=True,
                 drop_unary=True):
        split = split
        data_path = cfg['task']['src'].replace('$root', cfg['task']['root'])
        vocab = cfg['vocab']
        context_len = cfg['model']['arch']['context_len']
        scale_lp = cfg['task']['scale_lp']
        target = cfg['task']['target']
        root = cfg['task']['root']
        limit = cfg['limit']
        k = cfg['model']['arch'].get('k', None)
        scale = cfg['model']['misc'].get('scale', True)

        self.main_data =  MMCTDataset(split=split, src = data_path, 
                                   vocab = vocab, 
                                   context_len = context_len,
                                   scale_lp = scale_lp,
                                   target= target,
                                   root = root,
                                   limit = limit,
                                   k =k )
        self.n_train = len(self.main_data)

        if split == 'train':
            self.trainset, self.valset = _split_train_val(
                self.main_data,
                cfg.get("val_split_ratio", 0.2),
                cfg.get("seed", 12345),
            )
            self.trainset.configure_target_scaling() # type: ignore
            self.n_train = len(self.trainset)
            self.n_val = len(self.valset)
        
            val_batch_size = 2**round(np.log2(self.n_val)-4)
            if val_batch_size < 2**7:
                val_batch_size = 2**7
            if val_batch_size > 2**12:
                val_batch_size = 2**12

            self.val_batch_size = val_batch_size
            
        # Load the train and validation data before fitting the network
        train_batch_size = 2**round(np.log2(self.n_train)-4)
        if train_batch_size < 2**7:
            train_batch_size = 2**7
        if train_batch_size > 2**12:
            train_batch_size = 2**12
        # batch_size = 2**7

        
        if split == 'train':
            self.train_batch_size = train_batch_size
        else:
            self.batch_size = train_batch_size
        self.pin_memory = pin_memory
        self.num_workers = num_workers
        self.shuffle = shuffle
        self.random_state = random_state

    def get_data_loaders(self, inference=False):
        '''
        Input the dataset, get train test split
        '''
        # shuffle = not inference  # don't shuffle data when inferencing
        if inference:
            test_loader = DataLoader(self.main_data,
                                     batch_size=self.batch_size,
                                     pin_memory=self.pin_memory,
                                     shuffle=False,
                                     num_workers=self.num_workers)
            return test_loader

        train_loader = DataLoader(self.trainset,
                                 batch_size=self.train_batch_size,
                                 pin_memory=self.pin_memory,
                                 shuffle=True,
                                 num_workers=self.num_workers)

        val_loader = DataLoader(self.valset,
                                batch_size=self.val_batch_size,
                                pin_memory=self.pin_memory,
                                shuffle=False,
                                num_workers=self.num_workers)
        return train_loader, val_loader
# class CrystalsTokenized(pl.LightningDataModule):
#     """
#     PyTorch Lightning DataModule for loading tokenized crystal datasets.
#     """

#     def __init__(self, trainset, valset, testset, batch_size, test_batch_size, num_workers):
#         super().__init__()

#         self.data_train = trainset
#         self.data_val = valset
#         self.data_test = testset

#         self.dl_args = {
#             "batch_size": batch_size,
#             "num_workers": num_workers,
#             "pin_memory": True,
#             "persistent_workers": False,
#         }
#         self.test_dl_args = {
#             **self.dl_args,
#             "batch_size": test_batch_size,
#         }
#     def setup(self, stage):
#         return super().setup(stage)

#     def train_dataloader(self):
#         if self.data_train is not None:
#             return DataLoader(self.data_train, shuffle=True, **self.dl_args)

#     def val_dataloader(self):
#         if self.data_val is not None:
#             return DataLoader(self.data_val, shuffle=False, **self.dl_args)

#     def test_dataloader(self):
#         if self.data_test is not None:
#             return DataLoader(self.data_test, shuffle=False, **self.test_dl_args)


class FeatureTokens(Dataset):
    """
    Base dataset class to load features and tokenize formula + space group.
    """

    def __init__(
        self,
        split: str,
        src: str,
        vocab: Dict,
        context_len: Dict[str, Any],
        scale_lp: bool = False,
        target: str = "Eform",
        dtype: torch.dtype = torch.float32,
        augment: Optional[Dict] = None,
        root: str = "",
        limit: Optional[int] = None,
        target_scaler: Optional[Scaler] = None,
        **kwargs,
    ):
        if root is None:
            root = ROOT

        if isinstance(root, Path):
            root = str(root)

        data_path = src.replace("$root", root)

        self.dtype = dtype
        # dict() prevents OmegaConf re-wrapping vocab["tokens"] as a struct DictConfig,
        # which would cause ConfigKeyError on "in" lookups for unknown keys
        self.vocab = dict(vocab["tokens"])
        self.token_fn = tokenizer()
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

        self.augment = augment
        self.context_len = context_len
        self.target = target
        self.target_scaler = target_scaler
        self.k = kwargs.get("k", None)

        self.data_path = data_path
        self.split = split
        self.limit = limit
        self.data = self.load_data()

    def load_data(self):
        try:
            data = self.load_csv()
        except Exception as e:
            rank_zero_info(f"Failed to load data from {self.data_path}: {e}")
            raise KeyError(f"{self.data_path} not avaiable as source for data")
        return data

    def load_csv(self):
        data_dir = Path(self.data_path)
        data_path = self._resolve_data_path(data_dir)
        data = self._read_dataframe(data_path)
        data = self._slice_data(data)
        data = self._normalize_fold_column(self._select_feature_columns(data))
        data.reset_index(drop=True, inplace=True)
        return data

    def _resolve_data_path(self, data_dir: Path) -> Path:
        raw_csv_path = data_dir / f"{self.split}_data.csv"
        if self.k is None:
            return raw_csv_path

        cached_path = data_dir / str(self.k) / f"{self.split}_data.parquet"
        if cached_path.is_file():
            rank_zero_info(
                f"Loading precomputed geometry dataframe for split={self.split} k={self.k} from {cached_path}",
            )
            return cached_path

        if not raw_csv_path.is_file():
            return raw_csv_path

        rank_zero_info(
            f"Precomputed geometry dataframe not found for split={self.split} k={self.k} at {cached_path}",
        )

        self._run_geometry_precompute(raw_csv_path, cached_path)
        if cached_path.is_file():
            rank_zero_info(
                f"Loading newly precomputed geometry dataframe for split={self.split} k={self.k} from {cached_path}",
            )
            return cached_path

        rank_zero_info(
            f"Precomputed geometry dataframe still missing at {cached_path}; loading {raw_csv_path} and "
            f"computing PDD on the fly",
            cached_path,
            raw_csv_path,
        )
        return raw_csv_path

    def _read_dataframe(self, path: Path) -> pd.DataFrame:
        suffix = path.suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(path)
        if suffix in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        if suffix in {".pkl", ".pickle"}:
            return pd.read_pickle(path)
        raise ValueError(f"Unsupported dataframe format: {path.suffix}")

    @overload
    def _slice_data(self, inputs: pd.DataFrame, outputs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]: ...
    
    @overload
    def _slice_data(self, inputs: pd.DataFrame, outputs: None = None) -> pd.DataFrame: ...
    
    def _slice_data(self, inputs: pd.DataFrame, outputs: pd.DataFrame | None = None) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
        """
        for debugging purpose
        """
        if not self.limit:
            if outputs is not None:
                return inputs, outputs
            return inputs
        if outputs is None and isinstance(inputs, pd.DataFrame) and "Fold" in inputs:
            return self._slice_fold_dataframe(inputs)
        inputs = inputs.iloc[: min(self.limit, len(inputs))]
        if outputs is not None:
            min_ = min(self.limit, len(outputs))
            if hasattr(outputs, "iloc"):
                outputs = outputs.iloc[:min_]
            else:
                outputs = outputs[:min_]
            return inputs, outputs
        return inputs

    
    
    def _run_geometry_precompute(self, input_path: Path, output_path: Path) -> None:
        script_path = ROOT / "scripts" / "precompute_geometry.py"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(script_path),
            str(input_path),
            str(output_path),
            "--k",
            str(self.k),
        ]
        LOGGER.info(
            "Geometry cache missing; running precompute command: %s",
            " ".join(command),
        )
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            LOGGER.warning(
                "Geometry precompute failed with exit code %s; falling back to "
                "on-the-fly PDD computation",
                exc.returncode,
            )

    def _normalize_fold_column(self, csv: pd.DataFrame) -> pd.DataFrame:
        if "Fold" not in csv.columns:
            return csv

        csv = csv.copy()
        numeric = pd.to_numeric(csv["Fold"], errors="coerce")
        if numeric.notna().all():
            if (numeric % 1 == 0).all():
                csv["Fold"] = numeric.astype(int)
            else:
                csv["Fold"] = numeric
        return csv

    def _select_feature_columns(self, csv: pd.DataFrame) -> pd.DataFrame:
        cols = [
            "Formulae",
            "Space Group",
            "a",
            "b",
            "c",
            "alpha",
            "beta",
            "gamma",
            self.target,
        ]
        missing = [col for col in cols if col not in csv.columns]
        if missing:
            raise ValueError(
                f"Missing required column(s) {missing} in {self.split}_data.csv "
                f"loaded from {self.data_path}"
            )
        optional_cols = [
            "Fold",
            "Wyckoff",
            "cif_path",
            "cif",
            "positions_fractional",
            "pdd",
            "geo_tokens",
        ]
        cols.extend(col for col in optional_cols if col in csv.columns)

        return csv.loc[:, cols].copy()

    def _balanced_limit_counts(self, group_sizes: List[int]) -> List[int]:
        if not group_sizes:
            return []

        total = sum(group_sizes)
        limit = min(self.limit, total)
        if limit >= total:
            return group_sizes
        if limit < len(group_sizes):
            raise ValueError(
                "limit must be at least the number of Fold values to keep every fold represented"
            )

        base = limit // len(group_sizes)
        remainder = limit % len(group_sizes)
        counts = [
            min(size, base + (1 if idx < remainder else 0))
            for idx, size in enumerate(group_sizes)
        ]

        leftover = limit - sum(counts)
        while leftover > 0:
            updated = False
            for idx, size in enumerate(group_sizes):
                if counts[idx] < size:
                    counts[idx] += 1
                    leftover -= 1
                    updated = True
                    if leftover == 0:
                        break
            if not updated:
                break
        return counts

    def _slice_fold_dataframe(self, data: pd.DataFrame) -> pd.DataFrame:
        groups = [group for _, group in data.groupby("Fold", sort=True)]
        counts = self._balanced_limit_counts([len(group) for group in groups])
        return pd.concat(
            [group.iloc[:count] for group, count in zip(groups, counts)],
            ignore_index=True,
        )

    def __len__(self):
        return len(self.data)

    def fit_target_scaler(self):
        self.target_scaler = Scaler(self.data[self.target].to_numpy(dtype=float))
        return self.target_scaler

    def set_target_scaler(self, scaler: Optional[Scaler]):
        self.target_scaler = scaler

    def target_tensor(self, idx: int):
        y = self.data.iloc[idx][self.target]
        y = torch.as_tensor(y, dtype=self.dtype)
        if self.target_scaler is not None:
            y = self.target_scaler.scale(y).to(dtype=self.dtype)
        return y

    def scale_target_values(self, values):
        if self.target_scaler is None:
            return torch.as_tensor(values, dtype=self.dtype)
        return self.target_scaler.scale(values).to(dtype=self.dtype)

    def unscale_target(self, values):
        if self.target_scaler is None:
            return torch.as_tensor(values, dtype=self.dtype)
        return self.target_scaler.unscale(values).to(dtype=self.dtype)

    def __getitem__(self, idx: int):
        return self.data.iloc[idx]

class MMCTDataset(FeatureTokens):
    def __init__(
        self,
        split: str,
        src: str,
        vocab: Dict,
        context_len: Dict[str, str] = {},
        scale_lp: bool = False,
        target: str = "Eform",
        dtype: torch.dtype = torch.float32,
        augment: Optional[Dict] = None,
        root: str = "",
        limit: Optional[int] = None,
        target_scaler: Optional[Scaler] = None,
        **kwargs,
    ):
        k = kwargs.get('k', 256)
        super().__init__(
            split,
            src,
            vocab,
            context_len,
            scale_lp,
            target,
            dtype,
            augment,
            root,
            limit,
            target_scaler=target_scaler,
            k=k
        )
        use_atom_fractions = vocab.get("use_atom_fractions", True)
        self.use_atom_fractions = use_atom_fractions
        if use_atom_fractions:
            self.cw_dtype = torch.float32
        else:
            self.cw_dtype = torch.int32
        # Tokenize composition
        self.data[
            [
                "comp_tokens",
                "comp_weights",
            ]
        ] = self.data.apply(
            lambda row: self.token_fn['comp'](
                row["Formulae"],
                self.vocab["comp"],
            ),
            axis=1,
            result_type="expand",
        )
        # Tokenize space group
        self.data["sg_tokens"] = self.data.apply(
            lambda row: self.token_fn['sg'](row["Space Group"], self.vocab["sg"]),
            axis=1,
        )
        # Tokenize wyckoff positions
        self.data[["wk_els", "wk_pos"]] = (
            self.data.apply(
                lambda row: self.token_fn['wk'](
                    row["Wyckoff"], self.vocab["comp"]
                ),
                axis=1,
                result_type="expand",
            )
        )
        # get atomic representation
        geometry_fn = self.token_fn['geo']

        def tokenize_geometry(row):
            cif_path = row["cif_path"] if "cif_path" in row else None
            cif_string = row["cif"] if "cif" in row else None
            lattice_parameters = (
                row["geometry"]
                if "geometry" in row
                else [
                    row["a"],
                    row["b"],
                    row["c"],
                    row["alpha"],
                    row["beta"],
                    row["gamma"],
                ]
            )
            coords = (
                row["positions_fractional"] if "positions_fractional" in row else None
            )

            return geometry_fn(
                k,
                self.vocab["comp"],
                cif_path,
                cif_string,
                row["Formulae"],
                lattice_parameters,
                coords,
            )

        if set(GEOMETRY_COLUMNS).issubset(self.data.columns):
            rank_zero_debug(
                f"Using precomputed PDD columns for split={self.split} k={k} from {self.data_path}"
            )
            self.data["pdd"] = self.data["pdd"].apply(
                normalize_cached_pdd
            )
            self.data["geo_tokens"] = self.data["geo_tokens"].apply(
                normalize_cached_geo_tokens
            )
        else:
            rank_zero_debug(
                f"Computing PDD on the fly for \
                  split={self.split} k={k} from {self.data_path}"
            )
            self.data[["pdd", "geo_tokens"]] = self.data.swifter.apply(
                tokenize_geometry,
                axis=1,
                result_type="expand",
            )
        self.k = k

    def drop(self, mis_tok, exp_len):
        return [mis_tok] * exp_len

    def __getitem__(self, idx: int):
        # compostion tokens
        if self.use_atom_fractions:
            cw_tkn = 1
        else:
            cw_tkn = 0
        pad_token = self.vocab["comp"]["[PAD]"]
        x_c = self.data.iloc[idx]["comp_tokens"]
        x_cw = self.data.iloc[idx]["comp_weights"]

        comp_len = self.context_len["comp"]

        x_c = x_c[:comp_len] + [pad_token] * max(0, comp_len - len(x_c))
        x_cw = x_cw[:comp_len] + [pad_token] * max(0, comp_len - len(x_cw))
        

        if self.augment and self.augment["drop"]["comp"]:
            r = random.randint(0, 1)
            if r:
                x_c = self.drop(self.vocab["comp"]["[MISSING]"], comp_len)
                x_cw = self.drop(self.vocab["comp"]["[MISSING]"], comp_len)
                if self.use_atom_fractions:
                    x_cac = 0

        # space group tokens
        x_s = self.data.iloc[idx]["sg_tokens"]

        if self.augment and self.augment["drop"]["sg"] and self.context_len is not None:
            r = random.randint(0, 1)
            if r:
                x_s = self.drop(self.vocab["sg"]["[MISSING]"], self.context_len["sg"])

        # lattice parameters
        x_lp = torch.as_tensor(
            self.data.iloc[idx][["a", "b", "c", "alpha", "beta", "gamma"]].tolist()
        )
        if self.scale:
            x_lp = (x_lp - self.scale["mean"]) / self.scale["std"]

        if self.augment and self.augment["drop"]["lp"]:
            r = random.randint(0, 1)
            if r:
                x_lp = torch.as_tensor(self.drop(-1, 6))

        # wyckoff positions
        x_wke = self.data.iloc[idx]["wk_els"]
        x_wki = self.data.iloc[idx]["wk_pos"] # [ [1, 2, 3], [2, 4], [1, 4, 5]]

        wk_len = self.context_len['wk']

        x_wki = x_wki[:comp_len] + [[pad_token]] * max(0, comp_len - len(x_wki))
        x_wke = x_wke[:comp_len] + [pad_token] * max(0, comp_len - len(x_wke))
        
        x_wki = [ pos[:wk_len] + [pad_token] * max(0, wk_len - len(pos)) for pos in x_wki]


        if self.augment and self.augment["drop"]["wk"]:
            r = random.randint(0, 1)
            if r:
                x_wke = self.drop(self.vocab["comp"]["[MISSING]"], comp_len)
                x_wki = [[self.vocab["comp"]["[MISSING]"]]] * comp_len

        # geometric positions
        x_pdd = self.data.iloc[idx]["pdd"] # comp_len x k + 1
        x_pdde = self.data.iloc[idx]["geo_tokens"] # comp_len
        # pad pdd, dim 0, to wyckoff context length
        if x_pdd.shape[0] < comp_len:
            x_pdd = np.pad(
                x_pdd,
                ((0, comp_len - x_pdd.shape[0]), (0, 0)), # ((top, bottom), (left, right))
                mode='constant',
                constant_values=self.vocab["comp"]["[PAD]"]
            )
        else:
            x_pdd = x_pdd[:comp_len, :]

        x_pdde = x_pdde[:comp_len] + [pad_token] * max(0, comp_len - len(x_pdde))


        if self.augment and self.augment["drop"]["geo"]:
            r = random.randint(0, 1)
            if r:
                x_pdd = torch.full(x_pdd.shape, self.vocab['comp']['[MISSING]'], dtype=self.dtype)
                x_pdde = self.drop(self.vocab['comp']['[MISSING]'], x_pdde)
        
        return (
            (
                torch.as_tensor(x_c),
                torch.as_tensor(x_cw, dtype=self.cw_dtype),
                torch.as_tensor(x_s),
                torch.as_tensor(x_wke),
                torch.as_tensor(x_wki),
                torch.as_tensor(x_pdd),
                torch.as_tensor(x_pdde)
            ),
            x_lp.to(dtype=self.dtype),
            self.target_tensor(idx),
        )
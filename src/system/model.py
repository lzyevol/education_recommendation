"""Read-only WO-C model bundle. No training data or fitting dependencies."""

import csv
import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from src.knowledge.estimator import BKTParameters


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/results"
SYSTEM = RESULTS / "system"
HASHES = {
    "splits/folds.json": "bea32a02610ba202b6f937e55d531300d80ba3eac288434e0eeb8c7ba697c18d",
    "bkt_refit/report.json": "af4f3b154dbe06f9eb87b7b72d670f0c16fceea36c1e3341244f5519fd3e95b3",
    "priors/report.json": "c6abad33610d19c6c360050e0582f09328146004ab1eca9ee1eeabca6576dff5",
    "priors/prior_table.csv": "316f8fc05ce90621bbc2625abb0fe65255da8265ceab680b0e190a705f4e6f45",
}


@dataclass(frozen=True)
class Model:
    params: BKTParameters
    priors: Mapping[int, float]
    outer_fold: int | None
    fingerprint: str

    def describe(self):
        p = self.params
        return dict(outer_fold=self.outer_fold, L0=p.initial_mastery, G=p.guess,
                    T=p.transition, S=p.slip, alpha=5 if self.outer_fold is not None else None,
                    prior_policy=("WO-C 逐 KC 初值，训练未见时回退该折 L0"
                                  if self.outer_fold is not None else
                                  "合成演示无对应 KC 映射，统一回退冻结外折 0 的 L0"),
                    fingerprint=self.fingerprint)


class FrozenModels:
    def __init__(self, results=RESULTS):
        data = {}
        for name, digest in HASHES.items():
            raw = (results / name).read_bytes()
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"冻结模型文件校验失败 {name}")
            data[name] = raw
        self.fingerprint = hashlib.sha256("".join(HASHES.values()).encode()).hexdigest()
        folds = json.loads(data["splits/folds.json"])["outer_folds"]
        self.assignment = {uid: f["fold"] for f in folds for uid in f["eval_student_ids"]}
        refit = json.loads(data["bkt_refit/report.json"])
        wo_c = json.loads(data["priors/report.json"])
        self.development_events = wo_c["metrics"]["overall"]["count"]
        if (wo_c["protocol"] != "sliding_200_capped" or refit["protocol"] != wo_c["protocol"]
                or wo_c["split_sha256"] != HASHES["splits/folds.json"]
                or wo_c["refit_sha256"] != HASHES["bkt_refit/report.json"]
                or (wo_c["guess"], wo_c["transition"], wo_c["slip"]) != (0.20, 0.05, 0.15)
                or any(f["selected_alpha"] != 5 for f in wo_c["folds"])):
            raise ValueError("冻结模型口径不一致")
        tables = {i: {} for i in range(5)}
        for r in csv.DictReader(io.StringIO(data["priors/prior_table.csv"].decode("utf-8"))):
            if r["fallback"] == "0":
                tables[int(r["outer_fold"])][int(r["kc_id"])] = float(r["m0"])
        self.models = {}
        for row in refit["outer_parameters"]:
            i = row["outer_fold"]
            params = BKTParameters(row["selected_l0"], wo_c["transition"], wo_c["guess"],
                                   wo_c["slip"])
            self.models[i] = Model(params, MappingProxyType(tables[i]), i, self.fingerprint)
        self.synthetic = Model(self.models[0].params, MappingProxyType({}), None, self.fingerprint)

    def student(self, source: str, uid: int) -> Model:
        if source == "synthetic":
            return self.synthetic
        if source != "xes3g5m" or uid not in self.assignment:
            raise ValueError(f"学生 {uid} 无冻结外折，不能猜测模型")
        return self.models[self.assignment[uid]]

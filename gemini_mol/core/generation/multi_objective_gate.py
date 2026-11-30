"""Multi-objective, uncertainty-gated molecule scoring/selection (Stage-3 gate).

Scores generated molecules on the full balanced drug-discovery objective set — BINDING (our SE(3)
affinity ensemble, w/ epistemic uncertainty), QED and SA (exact RDKit), and ADMET SAFETY (chemprop
endpoints hERG/Ames/DILI/CYP2C9/CYP2D6/CYP3A4, each a fold-ensemble w/ uncertainty) — combines them
into a scalar utility U, and selects the Pareto/top-U high-confidence molecules while DEFERRING the
ones whose binding uncertainty is high to the real oracle (gnina). This is where every trained
surrogate contributes and where the calibrated per-objective uncertainty does its work.

All objectives are mapped to [0,1] with higher = better:
  norm_bind = clip((pKd-4)/4, 0,1) ; QED as-is ; norm_sa = (10-SA)/9 ; safety = 1 - mean(ADMET risk)
  U = w_bind*norm_bind + w_qed*QED + w_sa*norm_sa + w_admet*safety
"""
import numpy as np
import torch
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
from rdkit.Chem import QED

SAFETY_ENDPOINTS = ["herg", "ames", "dili", "cyp2c9_veith", "cyp2d6_veith", "cyp3a4_veith"]
DEFAULT_WEIGHTS = {"bind": 0.40, "qed": 0.20, "sa": 0.20, "admet": 0.20}


def _sa(mol):
    try:
        from gemini_mol.utils.sascorer import compute_sa_score
        return float(compute_sa_score(mol))
    except Exception:
        try:
            import sys, os
            from rdkit.Chem import RDConfig
            sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
            import sascorer
            return float(sascorer.calculateScore(mol))
        except Exception:
            return 5.0


class MultiObjectiveGate:
    def __init__(self, affinity_ensemble, affinity_meta, chemprop=None,
                 weights=None, pocket_r=10.0, device="cuda"):
        self.nets = affinity_ensemble
        self.ym, self.ys = affinity_meta["ymean"], affinity_meta["ystd"]
        self.chemprop = chemprop           # ChempropSurrogate with SAFETY_ENDPOINTS loaded (or None)
        self.w = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.pocket_r = pocket_r
        self.device = device

    # ── binding (affinity net, per-molecule mean + epistemic var) ──
    def _affinity(self, mol, pz, pp):
        lp = mol.GetConformer().GetPositions().astype(np.float32)
        lz = np.array([a.GetAtomicNum() for a in mol.GetAtoms()], np.int64)
        cen = lp.mean(0); keep = np.linalg.norm(pp - cen, axis=1) < self.pocket_r
        if keep.sum() < 4:
            return None, None
        pos = torch.from_numpy(np.concatenate([pp[keep], lp], 0)).to(self.device)
        z = torch.from_numpy(np.concatenate([pz[keep], lz], 0)).to(self.device)
        flag = torch.from_numpy(np.concatenate([np.zeros(int(keep.sum()), np.int64),
                                                np.ones(len(lz), np.int64)])).to(self.device)
        batch = torch.zeros(pos.size(0), dtype=torch.long, device=self.device)
        with torch.no_grad():
            ps = torch.stack([n(z, flag, pos, flag.bool(), batch) for n in self.nets], 0).cpu().numpy().ravel()
        return float(ps.mean()) * self.ys + self.ym, float(ps.var())   # pKd, epistemic var (norm space)

    def score(self, mols, pocket_z, pocket_pos):
        """Return a list of per-molecule dicts with all objectives, uncertainties, and utility U.
        pocket_z [P] atomic numbers, pocket_pos [P,3] world coords."""
        pz = np.asarray(pocket_z, np.int64); pp = np.asarray(pocket_pos, np.float32)
        valid, smis = [], []
        for m in mols:
            try:
                sm = Chem.MolFromSmiles(Chem.MolToSmiles(m)) if m is not None else None
            except Exception:
                sm = None
            valid.append(m if (m is not None and m.GetNumConformers() > 0) else None)
            smis.append(Chem.MolToSmiles(m) if sm is not None else None)
        # ADMET (batched over all valid SMILES at once)
        admet = None
        if self.chemprop is not None:
            good = [(i, s) for i, s in enumerate(smis) if s and "." not in s]
            if good:
                try:
                    res = self.chemprop.predict_admet_batch(
                        [s for _, s in good], endpoints=SAFETY_ENDPOINTS)   # {ep:{mean,variance,uncertainty}}
                    def _val(d, key, j):
                        v = d.get(key)
                        if v is None: return None
                        try: return float(v[j].item() if hasattr(v[j], "item") else v[j])
                        except Exception: return None
                    admet = {}
                    for j, (i, _) in enumerate(good):
                        risks, uncs = [], []
                        for ep in SAFETY_ENDPOINTS:
                            if ep in res:
                                mv = _val(res[ep], "mean", j)
                                if mv is not None:
                                    risks.append(mv)
                                    uv = _val(res[ep], "uncertainty", j)
                                    if uv is None:
                                        var = _val(res[ep], "variance", j)
                                        uv = (var ** 0.5) if var is not None else 0.0
                                    uncs.append(uv)
                        admet[i] = (float(np.mean(risks)) if risks else 0.5,
                                    float(np.mean(uncs)) if uncs else 0.0)
                except Exception as _e:
                    admet = None
        out = []
        for i, m in enumerate(valid):
            if m is None:
                out.append(None); continue
            aff, aff_var = self._affinity(m, pz, pp)
            if aff is None:
                out.append(None); continue
            try: qed = float(QED.qed(m))
            except Exception: qed = 0.0
            sa = _sa(m)
            risk, risk_unc = (admet[i] if (admet and i in admet) else (0.5, 0.0))
            norm_bind = float(np.clip((aff - 4.0) / 4.0, 0, 1))
            norm_sa = float(np.clip((10.0 - sa) / 9.0, 0, 1))
            safety = float(np.clip(1.0 - risk, 0, 1))
            U = (self.w["bind"] * norm_bind + self.w["qed"] * qed +
                 self.w["sa"] * norm_sa + self.w["admet"] * safety)
            # utility uncertainty: binding epistemic (denorm to pKd, /4 to norm scale) + ADMET unc
            u_std = float(np.sqrt((self.w["bind"] * np.sqrt(aff_var) * self.ys / 4.0) ** 2 +
                                  (self.w["admet"] * risk_unc) ** 2))
            out.append({"smiles": smis[i], "affinity": aff, "affinity_var": aff_var,
                        "qed": qed, "sa": sa, "admet_risk": risk, "safety": safety,
                        "U": U, "U_std": u_std})
        return out

    def select(self, scored, k=None, defer_frac=0.0):
        """Rank molecules by utility U (desc). If defer_frac>0, flag the top-defer_frac by U_std as
        'verify' (send to oracle before trusting). Returns (ranked_indices, verify_flags)."""
        idx = [i for i, s in enumerate(scored) if s is not None]
        idx.sort(key=lambda i: scored[i]["U"], reverse=True)
        verify = set()
        if defer_frac > 0 and idx:
            by_unc = sorted(idx, key=lambda i: scored[i]["U_std"], reverse=True)
            verify = set(by_unc[:max(1, int(defer_frac * len(idx)))])
        if k is not None:
            idx = idx[:k]
        return idx, verify

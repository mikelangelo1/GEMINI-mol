"""STEP 3b/3c: minimal LOCAL training loop for the atom-level fragment diffusion.
Reuses the coord model + the Trainer's helper methods; the ONLY change vs coord training is the
forward noising: ligand fragment atoms are noised as RIGID bodies (noise_ligand_fragments_torch),
linker atoms independently. x0 + type losses unchanged. Saves EMA checkpoints compatible with
a bounded local subset, to validate the approach before a full run.
Usage: PYTHONPATH=. python scripts/train_fragment_local.py <config> <out_dir> <steps> <subset> <batch>
"""
import sys, os, logging, time, json
import numpy as np, torch
from torch_geometric.data import Batch
from rdkit import Chem, RDLogger; RDLogger.DisableLog("rdApp.*")
logging.disable(logging.INFO)
from gemini_mol.cli.train import load_config_with_includes, create_dataloaders
from gemini_mol.api.training_pipeline import TrainingPipeline
from gemini_mol.data.fragment_targets import decompose_mol
from gemini_mol.data.fragment_diffusion import FragmentForwardDiffusion

CFG = sys.argv[1] if len(sys.argv) > 1 else "configs/train-coord-local.yaml"
OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/train-fragment"
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 4000
SUBSET = int(sys.argv[4]) if len(sys.argv) > 4 else 4000
BATCH = int(sys.argv[5]) if len(sys.argv) > 5 else 4
os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BOND2RD = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE, 4: Chem.BondType.AROMATIC}

cfg = load_config_with_includes(CFG)
tl, vl = create_dataloaders(cfg, logging.getLogger())
ds = tl.dataset
pipe = TrainingPipeline.from_config(cfg, train_loader=tl, val_loader=vl, device=dev,
                                    output_dir=OUT, use_wandb=False)
model = pipe.model.to(dev); tr = pipe.trainer; diff = FragmentForwardDiffusion()
T = diff.T


def owner_of(d):
    el = np.asarray(d.ligand_element).reshape(-1); bi = np.asarray(d.ligand_edge_index)
    bt = np.asarray(d.ligand_bond_type).reshape(-1); pos = np.asarray(d.ligand_pos).reshape(-1, 3)
    rw = Chem.RWMol()
    for z in el: rw.AddAtom(Chem.Atom(int(z)))
    seen = set()
    for e in range(bi.shape[1]):
        a, b = int(bi[0, e]), int(bi[1, e]); k = (min(a, b), max(a, b))
        if a == b or k in seen or a >= len(el) or b >= len(el): continue
        seen.add(k); c = int(bt[e]) if e < len(bt) else 1
        rw.AddBond(a, b, BOND2RD.get(c, Chem.BondType.SINGLE))
        if c == 4:
            rw.GetBondBetweenAtoms(a, b).SetIsAromatic(True)
            rw.GetAtomWithIdx(a).SetIsAromatic(True); rw.GetAtomWithIdx(b).SetIsAromatic(True)
    m = rw.GetMol()
    try: Chem.SanitizeMol(m)
    except Exception: return None
    t = decompose_mol(m, pos)
    ow = t.atom_owner
    return ow if (ow is not None and len(ow) == len(el)) else None


owner_cache = {}
def get_owner(i):
    if i not in owner_cache:
        try: owner_cache[i] = owner_of(ds[i])
        except Exception: owner_cache[i] = None
    return owner_cache[i]


opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("optimizer", {}).get("lr", 2e-4)), weight_decay=0.01)
ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
EMA_DECAY = 0.999


def save_ckpt():
    torch.save({"ema_state_dict": ema, "model_state_dict": model.state_dict()},
               os.path.join(OUT, "best_model.pth"))


rng = np.random.default_rng(0)
hist = {"step": [], "loss": [], "coord": [], "type": []}
model.train(); t0 = time.time(); ema_loss = None; done = 0
while done < STEPS:
    # sample a batch of subset indices with valid fragment owners
    datas, owners = [], []
    while len(datas) < BATCH:
        i = int(rng.integers(0, min(SUBSET, len(ds))))
        ow = get_owner(i)
        if ow is None: continue
        datas.append(ds[i]); owners.append(ow)
    batch = Batch.from_data_list(datas).to(dev)
    lig_mask = batch.lig_flag.bool()
    x_0 = tr._get_positions(batch)
    if x_0 is None: continue
    x_0 = tr._center_and_normalize(x_0, lig_mask, batch)
    t = torch.randint(0, T, (batch.num_graphs,), device=dev)
    t_exp = tr._expand_timesteps(t, batch, x_0.shape[0])
    # RIGID-FRAGMENT noising, per molecule
    x_t = x_0.clone()
    ok = True
    for g in range(batch.num_graphs):
        lig_g = ((batch.batch == g) & lig_mask).nonzero(as_tuple=True)[0]
        if lig_g.numel() != len(owners[g]): ok = False; break
        ow = torch.as_tensor(owners[g], device=dev, dtype=torch.long)
        x_t[lig_g] = diff.noise_ligand_fragments_torch(x_0[lig_g], ow, int(t[g]))
    if not ok: continue
    x_t = torch.where(lig_mask.unsqueeze(-1), x_t, x_0)  # protein fixed context
    batch.pos = x_t
    type_state = tr._setup_type_diffusion(batch, lig_mask, t_exp)
    out = model(batch, timesteps=t_exp)
    disp = tr._equivariant_vector(out, x_0.shape[0])
    pred_x0 = x_t + disp
    coord_loss = tr._coord_loss(pred_x0, x_0, lig_mask, t_exp)
    type_loss = tr._type_loss(out, type_state, lig_mask)
    loss = coord_loss + type_loss
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if ema[k].dtype.is_floating_point: ema[k].mul_(EMA_DECAY).add_(v, alpha=1 - EMA_DECAY)
            else: ema[k].copy_(v)
    lv = float(loss.item()); ema_loss = lv if ema_loss is None else 0.98 * ema_loss + 0.02 * lv
    done += 1
    if done % 50 == 0:
        hist["step"].append(done); hist["loss"].append(ema_loss)
        hist["coord"].append(float(coord_loss.item())); hist["type"].append(float(type_loss.item()))
        print(f"step {done:5d}/{STEPS} | loss {ema_loss:.4f} | coord {float(coord_loss):.4f} "
              f"| type {float(type_loss):.4f} | {done/(time.time()-t0):.1f} it/s | cache {len(owner_cache)}", flush=True)
    if done % 500 == 0:
        save_ckpt()
        json.dump(hist, open(os.path.join(OUT, "logs", "frag_history.json"), "w"))
save_ckpt(); json.dump(hist, open(os.path.join(OUT, "logs", "frag_history.json"), "w"))
print("DONE", flush=True)

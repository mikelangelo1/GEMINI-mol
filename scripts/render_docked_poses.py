#!/usr/bin/env python3
"""
Docked pose visualization — publication quality.

Single-target: 3x2 grid of top-6 molecules in target pocket.
Dual-target:   3 columns x 2 rows — top-3 molecules, row 1 = 1HNY, row 2 = 3TOP.

Each cell: 3D pocket + ligand, property labels, 2D structure.
Different ligand colours per target. Single-colour 2D depictions.
Individual renders are kept in a subfolder for reuse.
"""

import json
import os
import sys

os.environ["PYMOL_HEADLESS"] = "1"
import pymol
from pymol import cmd

from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import Draw, AllChem

# ── Paths ────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
EXAMPLES = os.path.join(BASE, "examples")
OUT_DIR = os.path.join(RESULTS, "publication_figures")
RENDERS_DIR = os.path.join(OUT_DIR, "individual_renders")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(RENDERS_DIR, exist_ok=True)

PROTEINS = {
    "3TOP": os.path.join(EXAMPLES, "3TOP.pdb"),
    "1HNY": os.path.join(EXAMPLES, "1hny.pdb"),
}

# Ligand carbon colour per target (RGB 0-1)
LIGAND_COLORS = {
    "3TOP": {"name": "lig_cyan", "rgb": [0.0, 0.85, 0.85]},   # cyan
    "1HNY": {"name": "lig_magenta", "rgb": [0.85, 0.10, 0.85]},  # magenta
}

CONDITIONS = [
    {"name": "Single-3TOP", "dir": "single-3TOP", "target": "3TOP",
     "sort_key": "vina_3TOP"},
    {"name": "Single-1HNY", "dir": "single-1HNY", "target": "1HNY",
     "sort_key": "vina_1HNY"},
    {"name": "Dual-3TOP/1HNY", "dir": "dual-3TOP-1HNY", "target": "3TOP",
     "sort_key": "vina_avg"},
]

# ── Rendering settings ───────────────────────────────────────────────────
PANEL_3D_W, PANEL_3D_H = 900, 900
MOL2D_W, MOL2D_H = 350, 250


# ── Data helpers ─────────────────────────────────────────────────────────

def get_topN(condition, n=6):
    """Get top N molecules by Vina score."""
    scores_path = os.path.join(RESULTS, condition["dir"], "docking_scores.json")
    with open(scores_path) as f:
        data = json.load(f)
    molecules = data["molecules"]
    for mol in molecules:
        if condition["sort_key"] == "vina_avg":
            mol["_sort"] = (mol.get("vina_3TOP", 0) + mol.get("vina_1HNY", 0)) / 2
        else:
            mol["_sort"] = mol.get(condition["sort_key"], 0)
    molecules.sort(key=lambda m: m["_sort"])
    return molecules[:n]


def get_mol_properties(condition_dir, mol_name):
    """Get QED, SA, LogP from generation_results.json."""
    gen_path = os.path.join(RESULTS, condition_dir, "generation_results.json")
    with open(gen_path) as f:
        data = json.load(f)
    idx = int(mol_name.split("_")[1]) - 1
    mol_data = data["molecules"][idx]
    return {
        "qed": mol_data.get("qed", 0),
        "sa": mol_data.get("sa", 0),
        "logp": mol_data.get("logp", 0),
        "smiles": mol_data.get("smiles", ""),
    }


def get_vina_for_target(condition_dir, mol_name, target):
    """Get Vina score for a specific target from docking_scores.json."""
    scores_path = os.path.join(RESULTS, condition_dir, "docking_scores.json")
    with open(scores_path) as f:
        data = json.load(f)
    for mol in data["molecules"]:
        if mol["molecule"] == mol_name:
            return mol.get(f"vina_{target}", 0)
    return 0


# ── 3D rendering ─────────────────────────────────────────────────────────

def render_3d_pocket(protein_pdb, ligand_pdbqt, out_png, target="3TOP"):
    """
    Render protein pocket surface + ligand sticks + H-bonds + labels.
    Outstanding Dark Aesthetic: Black background, slate surface, cyan/magenta ligands.
    """
    if os.path.exists(out_png):
        return

    cmd.reinitialize()
    cmd.load(protein_pdb, "prot")
    cmd.load(ligand_pdbqt, "lig")

    # ── Remove Crystal Ligands and Waters ────────────────────────────
    cmd.remove("prot and not polymer")
    cmd.remove("hydro")

    # ── Pocket & Interaction selection ───────────────────────────────
    cmd.select("pocket", "byres (prot within 8.0 of lig)")
    cmd.select("near", "byres (prot within 4.5 of lig)")

    # ── Hide all ─────────────────────────────────────────────────────
    cmd.hide("everything")

    # 1. Protein pocket surface — beautifully transparent dark slate
    cmd.show("surface", "pocket")
    cmd.set_color("dark_glass", [0.25, 0.30, 0.35])
    cmd.color("dark_glass", "pocket")
    cmd.set("surface_color", "dark_glass", "pocket")
    cmd.set("transparency", 0.5, "pocket")
    cmd.set("surface_quality", 2)
    cmd.set("surface_type", 0)
    cmd.set("surface_color_smoothing", 1)
    cmd.set("surface_smooth_edges", 1)

    # 2. Interacting Residues — visible sticks
    cmd.show("sticks", "near and not name C+N+O+CA")
    cmd.color("grey40", "near and elem C")
    cmd.color("red", "near and elem O")
    cmd.color("blue", "near and elem N")
    cmd.set("stick_radius", 0.12, "near")

    # 3. Protein Cartoon context
    cmd.show("cartoon", "prot")
    cmd.color("gray30", "prot")
    cmd.set("cartoon_transparency", 0.8)

    # 4. Ligand — high contrast
    lig_col = LIGAND_COLORS[target]
    cmd.set_color(lig_col["name"], lig_col["rgb"])
    cmd.show("sticks", "lig")
    cmd.color(lig_col["name"], "lig and elem C")
    cmd.color("red", "lig and elem O")
    cmd.color("blue", "lig and elem N")
    cmd.set("stick_radius", 0.22, "lig")
    cmd.set("stick_ball", 0, "lig")

    # 5. H-bonds
    cmd.distance("hbonds", "lig", "near", 3.2, mode=2)
    cmd.set("dash_color", "yellow", "hbonds")
    cmd.set("dash_width", 3.0)
    cmd.set("dash_gap", 0.3)
    cmd.set("dash_length", 0.2)
    cmd.hide("labels", "hbonds")

    # 6. Residue Labels (Scaled down per user review of test6, Bold non-italic)
    cmd.select("interacting_res", "byres (near within 3.5 of lig)")
    cmd.label("interacting_res and name CA", "'%s%s' % (resn, resi)")
    cmd.set("label_color", "white")
    cmd.set("label_size", 30) # Good middle ground
    cmd.set("label_font_id", 10) # 10 is Sans-serif Bold (no italics)
    cmd.set("label_position", [2.5, 1.5, 1.5]) 
    cmd.set("label_outline_color", "black")

    # ── Camera and Cinematic Depth ───────────────────────────────────
    cmd.orient("lig")
    cmd.zoom("lig", 4.0)

    cmd.bg_color("black")
    cmd.set("opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("depth_cue", 1)
    cmd.set("fog_start", 0.65)
    cmd.set("fog", 0)
    cmd.set("specular", 0.3) 
    cmd.set("ambient", 0.5)
    cmd.set("direct", 0.8)
    cmd.set("reflect", 0.2)
    
    cmd.set("ray_shadows", 1)
    cmd.set("ray_shadow_decay_factor", 0.5)
    cmd.set("ray_shadow_decay_range", 1.0)
    cmd.set("ray_trace_mode", 0)

    cmd.viewport(PANEL_3D_W, PANEL_3D_H)
    cmd.ray(PANEL_3D_W, PANEL_3D_H, antialias=2)
    cmd.png(out_png, dpi=300)
    cmd.delete("all")


# ── 2D rendering ─────────────────────────────────────────────────────────

def render_2d_mol(smiles, out_png, color=(0.15, 0.15, 0.15)):
    """Render 2D depiction — single dark colour, thick bonds."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        img = Image.new("RGB", (MOL2D_W, MOL2D_H), "white")
        d = ImageDraw.Draw(img)
        d.text((MOL2D_W // 2, MOL2D_H // 2), "N/A", fill="grey", anchor="mm")
        img.save(out_png)
        return

    AllChem.Compute2DCoords(mol)
    drawer = Draw.MolDraw2DCairo(MOL2D_W, MOL2D_H)
    opts = drawer.drawOptions()
    opts.bondLineWidth = 3.0
    opts.addStereoAnnotation = False
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    with open(out_png, "wb") as f:
        f.write(drawer.GetDrawingText())


# ── Fonts ────────────────────────────────────────────────────────────────

def load_fonts():
    """Load publication fonts — larger sizes."""
    paths_bold = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    paths_reg = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    def _find(paths, size):
        for p in paths:
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
        return ImageFont.load_default()

    return {
        "title": _find(paths_bold, 36),
        "subtitle": _find(paths_reg, 24),
        "name": _find(paths_bold, 26),
        "scores": _find(paths_bold, 20),
        "row_label": _find(paths_bold, 28),
    }


# ── Composite — single-target (3x2) ─────────────────────────────────────

def composite_single(panels_3d, panels_2d, mol_names, vina_scores,
                     properties, out_path, title="", target_label=""):
    """3 columns x 2 rows grid for single-target conditions."""
    fonts = load_fonts()

    ncols, nrows = 3, 2
    n_panels = min(len(panels_3d), ncols * nrows)

    pad = 24
    border_w = 4
    panel_w = 540
    panel_3d_h = 460
    score_h = 70
    mol2d_h = 190
    cell_h = panel_3d_h + score_h + mol2d_h
    title_h = 65

    fig_w = ncols * panel_w + (ncols + 1) * pad
    fig_h = title_h + nrows * cell_h + (nrows + 1) * pad

    canvas = Image.new("RGB", (fig_w, fig_h), "white")
    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text((fig_w // 2, 8), title, fill="black", font=fonts["title"], anchor="mt")
    draw.text((fig_w // 2, 46), f"Target: {target_label}",
              fill="#555555", font=fonts["subtitle"], anchor="mt")

    for i in range(n_panels):
        col = i % ncols
        row = i // ncols
        x = pad + col * (panel_w + pad)
        y = title_h + pad + row * (cell_h + pad)

        # Dark border
        draw.rectangle(
            [x - border_w, y - border_w,
             x + panel_w + border_w - 1, y + cell_h + border_w - 1],
            outline="#222222", width=border_w,
        )

        # 3D panel
        img_3d = Image.open(panels_3d[i]).resize(
            (panel_w, panel_3d_h), Image.LANCZOS)
        canvas.paste(img_3d, (x, y))

        # Molecule name
        name_text = mol_names[i].replace("_", " ").title()
        draw.text((x + panel_w // 2, y + 12), name_text,
                  fill="white", font=fonts["name"], anchor="mt")

        # Score labels — two lines for readability
        y_score = y + panel_3d_h + 6
        props = properties[i]
        vina = vina_scores[i]
        line1 = f"Vina: {vina:.2f}    QED: {props['qed']:.3f}"
        line2 = f"SA: {props['sa']:.3f}    LogP: {props['logp']:.2f}"
        draw.text((x + panel_w // 2, y_score + 4), line1,
                  fill="black", font=fonts["scores"], anchor="mt")
        draw.text((x + panel_w // 2, y_score + 30), line2,
                  fill="black", font=fonts["scores"], anchor="mt")

        # Separator
        draw.line([(x + 10, y_score + 56), (x + panel_w - 10, y_score + 56)],
                  fill="#AAAAAA", width=1)

        # 2D depiction
        y_2d = y_score + score_h
        img_2d = Image.open(panels_2d[i])
        mol_resized = img_2d.resize(
            (min(panel_w - 40, MOL2D_W), min(mol2d_h - 10, MOL2D_H)),
            Image.LANCZOS)
        mx = x + (panel_w - mol_resized.width) // 2
        my = y_2d + (mol2d_h - mol_resized.height) // 2
        canvas.paste(mol_resized, (mx, my))

    canvas.save(out_path, dpi=(300, 300))
    print(f"  Saved: {out_path}")
    return out_path


# ── Composite — dual-target (3 cols, 2 rows: 1HNY top, 3TOP bottom) ─────

def composite_dual(mol_data_list, out_path, title="Dual-Target"):
    """
    3 columns x 2 rows.
    Row 0 = 1HNY docking, Row 1 = 3TOP docking. Same 3 molecules.
    """
    fonts = load_fonts()

    ncols = 3
    nrows = 2
    targets_order = ["1HNY", "3TOP"]

    pad = 24
    border_w = 4
    panel_w = 540
    panel_3d_h = 460
    score_h = 70
    mol2d_h = 190
    cell_h = panel_3d_h + score_h + mol2d_h
    title_h = 55
    row_label_w = 65

    fig_w = row_label_w + ncols * panel_w + (ncols + 1) * pad
    fig_h = title_h + nrows * cell_h + (nrows + 1) * pad

    canvas = Image.new("RGB", (fig_w, fig_h), "white")
    draw = ImageDraw.Draw(canvas)

    # Title
    draw.text((fig_w // 2, 8), title, fill="black", font=fonts["title"], anchor="mt")

    for row, target in enumerate(targets_order):
        y_row = title_h + pad + row * (cell_h + pad)

        # Row label (rotated target name)
        label_img = Image.new("RGBA", (cell_h, row_label_w), (255, 255, 255, 0))
        label_draw = ImageDraw.Draw(label_img)
        label_draw.text((cell_h // 2, row_label_w // 2), target,
                        fill="#333333", font=fonts["row_label"], anchor="mm")
        label_rot = label_img.rotate(90, expand=True)
        canvas.paste(label_rot, (2, y_row), label_rot)

        for col, md in enumerate(mol_data_list):
            x = row_label_w + pad + col * (panel_w + pad)
            y = y_row

            png_3d = md["renders_3d"][target]
            vina = md["vina"][target]
            props = md["props"]

            # Dark border
            draw.rectangle(
                [x - border_w, y - border_w,
                 x + panel_w + border_w - 1, y + cell_h + border_w - 1],
                outline="#222222", width=border_w,
            )

            # 3D
            img_3d = Image.open(png_3d).resize(
                (panel_w, panel_3d_h), Image.LANCZOS)
            canvas.paste(img_3d, (x, y))

            # Name
            name_text = md["name"].replace("_", " ").title()
            draw.text((x + panel_w // 2, y + 12), name_text,
                      fill="white", font=fonts["name"], anchor="mt")

            # Scores — two lines
            y_score = y + panel_3d_h + 6
            line1 = f"Vina: {vina:.2f}    QED: {props['qed']:.3f}"
            line2 = f"SA: {props['sa']:.3f}    LogP: {props['logp']:.2f}"
            draw.text((x + panel_w // 2, y_score + 4), line1,
                      fill="black", font=fonts["scores"], anchor="mt")
            draw.text((x + panel_w // 2, y_score + 30), line2,
                      fill="black", font=fonts["scores"], anchor="mt")

            draw.line([(x + 10, y_score + 56), (x + panel_w - 10, y_score + 56)],
                      fill="#AAAAAA", width=1)

            # 2D
            y_2d = y_score + score_h
            img_2d = Image.open(md["render_2d"])
            mol_resized = img_2d.resize(
                (min(panel_w - 40, MOL2D_W), min(mol2d_h - 10, MOL2D_H)),
                Image.LANCZOS)
            mx = x + (panel_w - mol_resized.width) // 2
            my = y_2d + (mol2d_h - mol_resized.height) // 2
            canvas.paste(mol_resized, (mx, my))

    canvas.save(out_path, dpi=(300, 300))
    print(f"  Saved: {out_path}")
    return out_path


# ── Pipelines ────────────────────────────────────────────────────────────

def process_single(condition):
    """Pipeline for single-target condition (3x2 grid, top 6)."""
    print(f"\n{'='*60}")
    print(f"  {condition['name']}")
    print(f"{'='*60}")

    top = get_topN(condition, 6)
    target = condition["target"]
    cond_dir = condition["dir"]
    protein_pdb = PROTEINS[target]

    panels_3d, panels_2d = [], []
    mol_names, vina_scores, properties = [], [], []

    for rank, mol in enumerate(top, 1):
        mol_name = mol["molecule"]
        vina = mol["_sort"]

        pdbqt_path = os.path.join(
            RESULTS, cond_dir, "docked_poses", target,
            f"{mol_name}_docked.pdbqt")
        if not os.path.exists(pdbqt_path):
            print(f"  WARNING: {pdbqt_path} not found, skipping")
            continue

        props = get_mol_properties(cond_dir, mol_name)

        # 3D render
        png_3d = os.path.join(RENDERS_DIR, f"3d_{cond_dir}_{target}_{mol_name}.png")
        print(f"  Rank {rank}: {mol_name} (Vina={vina:.2f}, QED={props['qed']:.3f})")
        render_3d_pocket(protein_pdb, pdbqt_path, png_3d, target=target)

        # 2D render
        png_2d = os.path.join(RENDERS_DIR, f"2d_{cond_dir}_{mol_name}.png")
        render_2d_mol(props["smiles"], png_2d)

        panels_3d.append(png_3d)
        panels_2d.append(png_2d)
        mol_names.append(mol_name)
        vina_scores.append(vina)
        properties.append(props)

    if len(panels_3d) < 6:
        print(f"  WARNING: Only {len(panels_3d)} panels (need 6)")
        return None

    out_path = os.path.join(OUT_DIR, f"fig_docked_{cond_dir}.png")
    composite_single(
        panels_3d, panels_2d, mol_names, vina_scores, properties,
        out_path, title=condition["name"], target_label=target)
    return out_path


def process_dual(condition):
    """Pipeline for dual-target: top 3, each docked in both targets."""
    print(f"\n{'='*60}")
    print(f"  {condition['name']} (dual-target)")
    print(f"{'='*60}")

    top = get_topN(condition, 3)
    cond_dir = condition["dir"]

    mol_data_list = []

    for rank, mol in enumerate(top, 1):
        mol_name = mol["molecule"]
        props = get_mol_properties(cond_dir, mol_name)
        print(f"  Rank {rank}: {mol_name} (Vina_avg={mol['_sort']:.2f})")

        renders_3d = {}
        for target in ["3TOP", "1HNY"]:
            pdbqt_path = os.path.join(
                RESULTS, cond_dir, "docked_poses", target,
                f"{mol_name}_docked.pdbqt")
            if not os.path.exists(pdbqt_path):
                print(f"    WARNING: {pdbqt_path} not found")
                continue

            png_3d = os.path.join(
                RENDERS_DIR, f"3d_{cond_dir}_{target}_{mol_name}.png")
            render_3d_pocket(PROTEINS[target], pdbqt_path, png_3d, target=target)
            renders_3d[target] = png_3d

        if len(renders_3d) < 2:
            print(f"    Skipping {mol_name} — missing docked poses")
            continue

        png_2d = os.path.join(RENDERS_DIR, f"2d_{cond_dir}_{mol_name}.png")
        render_2d_mol(props["smiles"], png_2d)

        vina_both = {
            "3TOP": get_vina_for_target(cond_dir, mol_name, "3TOP"),
            "1HNY": get_vina_for_target(cond_dir, mol_name, "1HNY"),
        }

        mol_data_list.append({
            "name": mol_name,
            "props": props,
            "renders_3d": renders_3d,
            "render_2d": png_2d,
            "vina": vina_both,
        })

    if len(mol_data_list) < 3:
        print(f"  WARNING: Only {len(mol_data_list)} molecules (need 3)")
        return None

    out_path = os.path.join(OUT_DIR, f"fig_docked_{cond_dir}.png")
    composite_dual(mol_data_list, out_path, title=condition["name"])
    return out_path


def main():
    pymol.finish_launching(["pymol", "-cq"])

    outputs = []
    for condition in CONDITIONS:
        if condition["sort_key"] == "vina_avg":
            path = process_dual(condition)
        else:
            path = process_single(condition)
        if path:
            outputs.append(path)

    print(f"\n{'='*60}")
    print("Structure visualizations complete:")
    for p in outputs:
        sz = os.path.getsize(p) / 1024
        print(f"  {os.path.basename(p)} ({sz:.0f} KB)")

    renders = [f for f in os.listdir(RENDERS_DIR) if f.endswith(".png")]
    print(f"\nIndividual renders kept in: {RENDERS_DIR} ({len(renders)} files)")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

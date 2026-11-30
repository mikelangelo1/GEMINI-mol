# Load structures
load examples/3TOP.pdb, protein
load results/3top-mo-custom/molecule_1.sdf, ligand

# Visual settings
bg_color white
set ray_shadows, 0
set antialias, 2

# Hide everything first
hide all

# Protein representation
show cartoon, protein
color slate, protein
# Show surface for binding pocket context (optional, can be messy without selection)
# show surface, protein
# set transparency, 0.5, protein

# Ligand representation
show sticks, ligand
color green, ligand
# Color by element
util.cba(157, "ligand", _self=cmd) 

# Highlight binding pocket residues (neighbors within 5A)
select pocket, byres protein within 5 of ligand
show sticks, pocket
util.cba(33, "pocket", _self=cmd)
color gray80, pocket

# Zoom to ligand
zoom ligand, 8

# Ray trace and save
ray 1200, 1200
png results/3top-mo-custom/hero_render_1.png

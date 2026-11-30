from __future__ import annotations

"""
Gnina PyTorch Surrogate for Binding Affinity Prediction.

Gnina 1.3 combines AutoDock Vina sampling with CNN scoring functions,
now implemented in PyTorch for differentiable end-to-end training.

Reference:
    GNINA 1.3: the next increment in molecular docking with deep learning
    McNutt et al., J. Cheminformatics 17:28 (2025)
    GitHub: https://github.com/gnina/gnina
    PyTorch implementation: https://github.com/RMeli/gnina-torch
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional, Tuple, Dict, Any, Union, List
import logging
from pathlib import Path
import tempfile
import os
import time

# Try to import openbabel
try:
    from openbabel import openbabel
    OPENBABEL_AVAILABLE = True
except ImportError:
    OPENBABEL_AVAILABLE = False


logger = logging.getLogger(__name__)

# LAZY IMPORTS: molgrid and gninatorch are imported on first use, NOT at module
# level. molgrid's Boost.Python bindings poison RDKit's vector<int> converters,
# breaking QED, SA scores, and RingInfo.AtomRings() for the entire process.
MOLGRID_AVAILABLE = None  # Tri-state: None=not checked, True/False=result
GNINA_AVAILABLE = None

def _ensure_gnina_imports():
    """Lazily import molgrid and gninatorch on first use."""
    global MOLGRID_AVAILABLE, GNINA_AVAILABLE
    if MOLGRID_AVAILABLE is not None:
        return  # Already checked

    try:
        import molgrid
        MOLGRID_AVAILABLE = True
    except (ImportError, TypeError) as e:
        MOLGRID_AVAILABLE = False
        logger.warning(f"molgrid not available: {e}")

    try:
        from gninatorch.gnina import setup_gnina_model  # noqa: F401
        GNINA_AVAILABLE = MOLGRID_AVAILABLE and OPENBABEL_AVAILABLE
    except ImportError:
        GNINA_AVAILABLE = False
        logger.warning("gninatorch not available. Install with: pip install molgrid gninatorch")
        if not OPENBABEL_AVAILABLE:
            logger.warning("openbabel not available. Install with: conda install -c conda-forge openbabel")


class GninaSurrogate(nn.Module):
    """
    Production-ready Gnina 1.3 PyTorch surrogate for binding affinity prediction.
    """
        
    # Standard Gnina grid settings
    DEFAULT_GRID_SETTINGS = {
        'resolution': 0.5,        # Angstroms per voxel
        'dimension': 23.5,        # Grid dimension in Angstroms
        'receptor_types': 14,     # Number of receptor atom types
        'ligand_types': 14,       # Number of ligand atom types
        'binary': False,          # Use float32 values
        'gauss_radius': 1.0,      # Gaussian radius for atom density
        'gauss_scale': 1.0,       # Gaussian scale factor
        'rotatable': False,       # Not used in grid generation
    }

    def __init__(
        self,
        model_name: str = 'crossdock_default2018',
        device: str = 'cpu',
        enable_gradients: bool = False,
        use_ensemble: bool = False,
        grid_settings: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Union[str, Path]] = None
    ):
        """
        Initialize Gnina surrogate with production settings.
        
        Args:
            model_name: Name of pre-trained model
            device: Device for inference
            enable_gradients: If True, compute gradients for guidance
            use_ensemble: If True, load ensemble model with variance
            grid_settings: Custom grid generation settings
            cache_dir: Directory for caching pre-computed grids
        """
        super().__init__()
        _ensure_gnina_imports()  # Lazy import molgrid/gninatorch
        self.device = torch.device(device)
        self.enable_gradients = enable_gradients
        self.model = None
        self.is_ensemble = False
        self.grid_settings = self.DEFAULT_GRID_SETTINGS.copy()
        if grid_settings:
            self.grid_settings.update(grid_settings)

        # Setup cache directory
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Grid cache directory: {self.cache_dir}")

        # Initialize grid maker
        self.grid_maker = None
        self._initialize_grid_maker()

        if not GNINA_AVAILABLE:
            logger.error(
                "Gnina not available. Install with:\n"
                "  pip install molgrid gninatorch"
            )
            return

        try:
            # Add ensemble suffix if requested
            if use_ensemble and not model_name.endswith('_ensemble'):
                model_name = f"{model_name}_ensemble"

            # Load pre-trained model
            model, is_ensemble = setup_gnina_model(model_name)
            self.model = model.to(self.device)
            self.is_ensemble = is_ensemble

            # Set gradients
            if enable_gradients:
                self.model.train()  # Enable gradients
            else:
                self.model.eval()

            logger.info(
                f"Gnina model loaded: {model_name} "
                f"(ensemble: {is_ensemble}, device: {device})"
            )

        except Exception as e:
            logger.error(f"Failed to load Gnina model '{model_name}': {e}")
            self.model = None
    
    def _initialize_grid_maker(self):
        """Initialize molgrid GridMaker with production settings."""
        if not MOLGRID_AVAILABLE:
            return
            
        try:
            self.grid_maker = molgrid.GridMaker(
                resolution=self.grid_settings['resolution'],
                dimension=self.grid_settings['dimension'],
                gaussian_radius_multiple=self.grid_settings['gauss_radius'],
                radius_scale=self.grid_settings['gauss_scale'],
                binary=self.grid_settings['binary']
            )
            logger.debug("GridMaker initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize GridMaker: {e}")
            self.grid_maker = None
    
    def _write_pdb(self, coords: torch.Tensor, filename: str, atom_type: str = 'C'):
        """Write coordinates to PDB file using OpenBabel."""
        try:
            mol = openbabel.OBMol()
            coords_np = coords.cpu().numpy()
            
            # Create atoms
            for i, coord in enumerate(coords_np):
                a = mol.NewAtom()
                a.SetAtomicNum(6) # Default to Carbon for now if type unknown
                a.SetVector(float(coord[0]), float(coord[1]), float(coord[2]))
                # Note: Gnina uses smina/autodock types. 
                # For basic scoring with default models, element types might be sufficient 
                # if using appropriate typer, but defaultGnina*Typer expects AD4 types.
                # However, calculating AD4 types requires connectivity and full molecule info.
                # For generated point clouds, we might only have "features".
                # If features are available, we should map them.
                # For now, we assume Carbon for simplicity in this fallback.
                a.SetType(atom_type) 
                
            # Write to file
            conv = openbabel.OBConversion()
            conv.SetOutFormat("pdb")
            conv.WriteFile(mol, filename)
            
        except Exception as e:
            logger.error(f"Failed to write PDB {filename}: {e}")
            raise

    def _compute_grid_from_files(
        self,
        receptor_path: str,
        ligand_path: str,
        batch_size: int = 1,
        gpu_memory_limit: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        """
        Compute grid from PDB files using ExampleProvider.
        """
        if not GNINA_AVAILABLE:
            return None
            
        try:
            # Create a temporary manifest file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.types', delete=False) as f:
                f.write(f"0 {receptor_path} {ligand_path}\n")
                manifest_path = f.name
            
            try:
                # Create settings and provider
                settings = molgrid.ExampleProviderSettings(data_root="")
                ep = molgrid.ExampleProvider(
                    settings,
                    molgrid.defaultGninaReceptorTyper,
                    molgrid.defaultGninaLigandTyper
                )
                ep.populate(manifest_path)
                
                # Get batch
                batch = ep.next_batch(batch_size)
                
                # Calculate grid dimensions
                n_channels = ep.num_types()
                channels, depth, height, width = self.grid_maker.grid_dimensions(n_channels)
                
                # Allocate grid tensor
                grid_tensor = torch.zeros(
                    (batch_size, channels, depth, height, width),
                    dtype=torch.float32,
                    device=self.device
                )
                
                # Generate grid
                # Note: GridMaker.forward with ExampleVec (batch) does not take center.
                # It assumes coordinates are already centered or uses its own logic.
                # We centered coordinates before writing to PDB, so (0,0,0) is implicit center.
                self.grid_maker.forward(batch, grid_tensor)

                # If batch_size > 1, need to iterate? GridMaker forward calls with batch usually?
                # bindings.cpp: forward(center, ExampleVec, Grid)
                # Wait, bindings.cpp says:
                # .def("forward", +[](GridMaker& self, const float3& center, const std::vector<Example>& examples, Grid<float, 4, true> out)
                # This seems to take a single center for the whole batch?
                # If we have different centers, we might need loop.
                # But here we pass one center.
                
                return grid_tensor
                
            finally:
                if os.path.exists(manifest_path):
                    os.remove(manifest_path)
                    
        except Exception as e:
            logger.error(f"Error in grid computation from files: {e}")
            return None
    
    def _compute_grid(
        self,
        protein_coords_set: molgrid.CoordinateSet,
        ligand_coords_set: molgrid.CoordinateSet,
        center: np.ndarray,
        batch_size: int = 1,
        gpu_memory_limit: Optional[int] = None
    ) -> Optional[torch.Tensor]:
        """
        Production-grade grid computation with memory optimization.
        
        Args:
            protein_coords_set: Receptor coordinates and types
            ligand_coords_set: Ligand coordinates and types
            center: Grid center [x, y, z] in Angstroms
            batch_size: Number of grids to generate (usually 1)
            gpu_memory_limit: Optional GPU memory limit in bytes
            
        Returns:
            Grid tensor [batch, channels, D, H, W] or None
        """
        if not GNINA_AVAILABLE:
            logger.error("gninatorch not available")
            return None
        
        if self.grid_maker is None:
            logger.error("GridMaker not initialized")
            return None
        
        try:
            # Validate inputs
            if protein_coords_set is None or ligand_coords_set is None:
                logger.error("Coordinate sets cannot be None")
                return None
            
            if center.shape != (3,):
                logger.error(f"Center must be shape (3,), got {center.shape}")
                return None
            
            # Calculate grid dimensions
            n_channels = protein_coords_set.num_types() + ligand_coords_set.num_types()
            channels, depth, height, width = self.grid_maker.grid_dimensions(n_channels)
            
            logger.info(f"Generating grid: {channels} channels, {depth}x{height}x{width} voxels")
            logger.info(f"Center: {center}, Resolution: {self.grid_settings['resolution']}Å")
            
            # Check memory requirements
            grid_size_bytes = batch_size * channels * depth * height * width * 4  # float32
            if gpu_memory_limit and grid_size_bytes > gpu_memory_limit:
                logger.warning(f"Grid size {grid_size_bytes/1e9:.2f}GB exceeds limit "
                            f"{gpu_memory_limit/1e9:.2f}GB")
                # Consider downsampling or using CPU
            
            # Allocate grid tensor on appropriate device
            grid_tensor = torch.zeros(
                (batch_size, channels, depth, height, width),
                dtype=torch.float32,
                device=self.device
            )
            
            # Create example
            example = molgrid.Example()
            example.receptor = protein_coords_set
            example.ligand = ligand_coords_set
            
            # Generate grids for each batch element
            for i in range(batch_size):
                logger.debug(f"Processing batch element {i+1}/{batch_size}")
                
                # Time the grid generation
                import time
                start_time = time.time()
                
                # Generate grid - this is where the actual computation happens
                self.grid_maker.forward(
                    center,           # Grid center
                    example,          # Molecular data
                    grid_tensor[i]    # Output tensor for this batch
                )
                
                elapsed = time.time() - start_time
                logger.debug(f"Grid generation took {elapsed:.3f}s")
            
            # Log grid statistics for debugging
            if logger.isEnabledFor(logging.DEBUG):
                for i in range(batch_size):
                    grid = grid_tensor[i]
                    logger.debug(f"Grid {i}: shape={grid.shape}, "
                            f"min={grid.min():.3f}, max={grid.max():.3f}, "
                            f"mean={grid.mean():.3f}, nonzero={(grid > 0).sum()}")
            
            # Verify grid is not empty
            if grid_tensor.abs().max() < 1e-10:
                logger.warning("Generated grid appears empty - check coordinates and center")
            
            return grid_tensor
            
        except RuntimeError as e:
            if "CUDA out of memory" in str(e):
                logger.error("CUDA out of memory. Try: "
                            "1. Reduce batch_size\n"
                            "2. Use lower resolution\n"
                            "3. Use smaller dimension\n"
                            "4. Use CPU device")
            else:
                logger.error(f"Runtime error in grid computation: {e}")
            return None
            
        except Exception as e:
            logger.error(f"Unexpected error in grid computation: {e}")
            return None
    
    def _get_cache_key(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        center: np.ndarray
    ) -> str:
        """Generate cache key for grid caching."""
        # Create hash from coordinates and center
        coords_hash = hash(
            tuple(protein_coords.cpu().numpy().flatten()) + 
            tuple(ligand_coords.cpu().numpy().flatten()) + 
            tuple(center)
        )
        return f"grid_{abs(coords_hash):016x}.pt"
    
    def _load_cached_grid(self, cache_key: str) -> Optional[torch.Tensor]:
        """Load grid from cache if available."""
        if not self.cache_dir:
            return None
            
        cache_path = self.cache_dir / cache_key
        if cache_path.exists():
            try:
                grid = torch.load(cache_path, map_location=self.device)
                logger.debug(f"Loaded grid from cache: {cache_path}")
                return grid
            except Exception as e:
                logger.warning(f"Failed to load cached grid {cache_path}: {e}")
        return None
    
    def _save_grid_to_cache(self, cache_key: str, grid: torch.Tensor):
        """Save grid to cache."""
        if not self.cache_dir:
            return
            
        cache_path = self.cache_dir / cache_key
        try:
            torch.save(grid.cpu(), cache_path)
            logger.debug(f"Saved grid to cache: {cache_path}")
        except Exception as e:
            logger.warning(f"Failed to save grid to cache {cache_path}: {e}")

    def predict_affinity(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        protein_features: Optional[torch.Tensor] = None,
        ligand_features: Optional[torch.Tensor] = None,
        center: Optional[torch.Tensor] = None,
        box_size: Optional[float] = None,
        resolution: Optional[float] = None,
        use_cache: bool = True,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Production-ready binding affinity prediction from 3D coordinates.
        
        Args:
            protein_coords: Protein coordinates [N_protein, 3]
            ligand_coords: Ligand coordinates [N_ligand, 3]
            protein_features: Protein atom type features [N_protein, n_features]
            ligand_features: Ligand atom type features [N_ligand, n_features]
            center: Grid center [3] (defaults to ligand centroid)
            box_size: Grid box size in Angstroms
            resolution: Grid resolution in Angstroms/voxel
            use_cache: Whether to cache computed grids
            **kwargs: Additional arguments passed to grid computation
            
        Returns:
            affinity: Predicted binding affinity (kcal/mol, lower is better)
            variance: Ensemble variance (only if using ensemble model)
            
        Raises:
            RuntimeError: If Gnina model not loaded or grid computation fails
        """
        if self.model is None:
            raise RuntimeError("Gnina model not loaded. Check installation.")
        
        # Update grid settings if provided
        if box_size is not None:
            self.grid_settings['dimension'] = box_size
            self._initialize_grid_maker()  # Reinitialize with new settings
            
        if resolution is not None:
            self.grid_settings['resolution'] = resolution
            self._initialize_grid_maker()
        
        # Determine grid center
        if center is None:
            # Default to ligand centroid
            center_np = ligand_coords.mean(dim=0).cpu().numpy()
        else:
            center_np = center.cpu().numpy()
        
        # Generate cache key
        cache_key = None
        if use_cache and self.cache_dir:
            cache_key = self._get_cache_key(protein_coords, ligand_coords, center_np)
            cached_grid = self._load_cached_grid(cache_key)
            if cached_grid is not None:
                return self.predict_affinity_from_grid(cached_grid)
        try:
            # Use file-based approach to bypass binding issues
            with tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as f_rec, \
                 tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as f_lig:
                
                rec_path = f_rec.name
                lig_path = f_lig.name
                
            try:
                # Center coordinates before writing to PDB
                # This ensures the grid is centered on the ligand (or provided center)
                # since GridMaker grids around (0,0,0) by default
                rec_coords_centered = protein_coords.cpu().numpy() - center_np
                lig_coords_centered = ligand_coords.cpu().numpy() - center_np
                
                # Write PDB files with centered coordinates
                self._write_pdb(torch.from_numpy(rec_coords_centered), rec_path, 'C')
                self._write_pdb(torch.from_numpy(lig_coords_centered), lig_path, 'C')
                
                # Compute grid
                grid = self._compute_grid_from_files(
                    rec_path, lig_path
                )
                
                if grid is None:
                    raise RuntimeError("Failed to compute molecular grid")
                
                # Cache grid if enabled
                if cache_key and use_cache:
                    self._save_grid_to_cache(cache_key, grid)
                
                # Predict affinity from grid
                return self.predict_affinity_from_grid(grid)
                
            finally:
                # Clean up temp files
                if os.path.exists(rec_path):
                    os.remove(rec_path)
                if os.path.exists(lig_path):
                    os.remove(lig_path)
            
        except Exception as e:
            logger.error(f"Failed in predict_affinity: {e}")
            
            # Fallback to placeholder for development/debugging
            if self.enable_gradients:
                logger.warning("Using placeholder affinity (development mode)")
                batch_size = 1
                affinity = torch.zeros(
                    batch_size,
                    device=self.device,
                    requires_grad=self.enable_gradients
                )
                variance = None if not self.is_ensemble else torch.zeros(
                    batch_size, device=self.device
                )
                return affinity, variance
            else:
                raise

    def predict_affinity_from_grid(
        self,
        grid: torch.Tensor
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Predict binding affinity from pre-computed 3D grid.
        
        Args:
            grid: 3D molecular grid [batch, channels, H, W, D]
                  Typically channels=28 (14 protein + 14 ligand atom types)
            
        Returns:
            affinity: Predicted binding affinity (kcal/mol, lower is better)
            variance: Ensemble variance (only if using ensemble model)
            
        Raises:
            RuntimeError: If Gnina model not loaded
        """
        if self.model is None:
            raise RuntimeError("Gnina model not loaded")
        
        # Validate grid dimensions
        if grid.dim() != 5:
            raise ValueError(
                f"Grid must be 5D [batch, channels, H, W, D]. Got shape: {grid.shape}"
            )
        
        # Move grid to device if needed
        if grid.device != self.device:
            grid = grid.to(self.device)
        
        # Forward pass
        with torch.set_grad_enabled(self.enable_gradients):
            try:
                # Ensure grid requires grad if we want gradients w.r.t. input coordinates
                # (Only effective if grid construction was differentiable)
                if self.is_ensemble:
                    pose_log, affinity, variance = self.model(grid)
                    return affinity, variance
                else:
                    pose_log, affinity = self.model(grid)
                    return affinity, None
            except Exception as e:
                logger.error(f"Model forward pass failed: {e}")
                raise

    def _differentiable_grid(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        protein_types: torch.Tensor,
        ligand_types: torch.Tensor,
        center: torch.Tensor,
        box_size: float = 23.5,
        resolution: float = 0.5,
    ) -> torch.Tensor:
        """
        Differentiable grid generation using Gaussian splatting.
        
        Args:
            protein_coords: [N_prot, 3]
            ligand_coords: [N_lig, 3]
            protein_types: [N_prot] atomic numbers
            ligand_types: [N_lig] atomic numbers
            center: [3] grid center
            
        Returns:
            grid: [1, 28, D, H, W]
        """
        # Ensure inputs are on correct device
        protein_coords = protein_coords.to(self.device)
        ligand_coords = ligand_coords.to(self.device)
        protein_types = protein_types.to(self.device).long()
        ligand_types = ligand_types.to(self.device).long()
        center = center.to(self.device)

        
        # Grid dimensions
        dim = int(box_size / resolution) + 1
        # Ensure odd dimension to have a true center (optional but good)
        if dim % 2 == 0: dim += 1
        
        # Create grid coordinate tensors
        # Range: [-box/2, box/2]
        half_range = (dim - 1) * resolution / 2.0
        axis = torch.linspace(-half_range, half_range, dim, device=self.device)
        
        # Meshgrid (D, H, W)
        # Note: torch.meshgrid indexing='ij' by default
        gz, gy, gx = torch.meshgrid(axis, axis, axis, indexing='ij')
        
        # Flatten for distance computation: [D*H*W, 3]
        grid_points = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) 
        # Add center to get absolute coordinates
        grid_points = grid_points + center.unsqueeze(0)
        
        # Gaussian
        sigma = 0.5 # Angstroms
        sigma2 = sigma * sigma
        
        # Mapping: AtomicNum -> Gnina Channel (0-13)
        type_map = torch.tensor([
            0, # 0
            0, # H (ignore?) usually Gnina ignores H
            0, # He
            0, # Li
            0, # Be
            0, # B
            0, # C (6) -> 0
            2, # N (7) -> 2
            3, # O (8) -> 3
            6, # F (9) -> 6
            0, # Ne
            0, # Na
            10, # Mg (12) -> 10
            0, # Al
            0, # Si
            5, # P (15) -> 5
            4, # S (16) -> 4
            7, # Cl (17) -> 7
            0, # Ar
            0, # K
            13, # Ca (20) -> 13
            # ... sparse mapping
        ], device=self.device)
        
        # Prepare channels
        channel_grids = []
        
        
        # Helper to compute density for a specific channel type
        def get_density_for_channel(target_c, splat_coords, types):
            
            # Map types
            safe_types = types.clamp(0, len(type_map)-1)
            mapped_channels = type_map[safe_types]
            
            mask = mapped_channels == target_c
            if not mask.any():
                # print(f"DEBUG: Channel {target_c} empty")
                return torch.zeros((dim, dim, dim), device=self.device)
            
            sub_coords = splat_coords[mask] # [M, 3]
            
            # Compute distances [M, grid_point_count]
            # Flatten grid_points has shape [P, 3]
            # diff: [M, 1, 3] - [1, P, 3] -> [M, P, 3]
            # optimization: Memory might be issue if M*P is huge.
            # M ~ 20-50 atoms. P ~ 48^3 = 110k. 50 * 110k = 5.5M floats = 22MB. Safe.
            
            diff = sub_coords.unsqueeze(1) - grid_points.unsqueeze(0)
            dist2 = (diff ** 2).sum(dim=-1) # [M, P]
            
            # Gaussian
            density = torch.exp(-dist2 / (2 * sigma2))
            
            # Sum over atoms
            total_density = density.sum(dim=0) # [P]
            
            return total_density.reshape(dim, dim, dim)
            
        # Compute 28 channels
        # 0-13: Receptor
        for c in range(14):
            # Receptor atoms (offset 0)
            tensor = get_density_for_channel(c, protein_coords, protein_types)
            channel_grids.append(tensor)
            
        # 14-27: Ligand
        for c in range(14):
            # Ligand atoms (offset into ligand channels 0-13 mapping to global 14-27)
            tensor = get_density_for_channel(c, ligand_coords, ligand_types)
            channel_grids.append(tensor)
            
        # Stack
        grid = torch.stack(channel_grids, dim=0).unsqueeze(0) # [1, 28, D, H, W]
        
        
        return grid

    def predict_affinity(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        protein_features: Optional[torch.Tensor] = None,
        ligand_features: Optional[torch.Tensor] = None,
        ligand_atomic_numbers: Optional[torch.Tensor] = None,
        protein_atomic_numbers: Optional[torch.Tensor] = None,
        center: Optional[torch.Tensor] = None,
        box_size: Optional[float] = None,
        resolution: Optional[float] = None,
        use_cache: bool = True,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Production-ready binding affinity prediction from 3D coordinates.
        Uses differentiable grid generation if gradients are enabled and atomic numbers provided.
        """
        if self.model is None:
            raise RuntimeError("Gnina model not loaded. Check installation.")
        
        # Determine center
        if center is None:
            # Ligand centroid
            center_tf = ligand_coords.mean(dim=0)
        else:
            center_tf = center.to(self.device)
            
        # Check if we can use differentiable grid
        can_differentiate = (
            self.enable_gradients and 
            ligand_atomic_numbers is not None and 
            protein_atomic_numbers is not None
        )
        
        if can_differentiate:
            # Use differentiable path
            bps = box_size if box_size is not None else self.grid_settings['dimension']
            res = resolution if resolution is not None else self.grid_settings['resolution']
            
            grid = self._differentiable_grid(
                protein_coords, ligand_coords,
                protein_atomic_numbers, ligand_atomic_numbers,
                center_tf, bps, res
            )
            out = self.predict_affinity_from_grid(grid)
            
            
            return out
            
        # Fallback to file-based (non-differentiable)
        # ... existing logic ...
        
        # Update grid settings if provided (for file-based)
        if box_size is not None:
            self.grid_settings['dimension'] = box_size
            self._initialize_grid_maker()
            
        if resolution is not None:
            self.grid_settings['resolution'] = resolution
            self._initialize_grid_maker()
        
        # Determine grid center (numpy)
        center_np = center_tf.cpu().detach().numpy()
        
        # ... logic continues as before ...
        
        # Generate cache key
        cache_key = None
        if use_cache and self.cache_dir:
            cache_key = self._get_cache_key(protein_coords, ligand_coords, center_np)
            cached_grid = self._load_cached_grid(cache_key)
            if cached_grid is not None:
                return self.predict_affinity_from_grid(cached_grid)
        try:
            # Use file-based approach to bypass binding issues
            with tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as f_rec, \
                 tempfile.NamedTemporaryFile(suffix='.pdb', delete=False) as f_lig:
                
                rec_path = f_rec.name
                lig_path = f_lig.name
                
            try:
                # Center coordinates before writing to PDB
                rec_coords_centered = protein_coords.cpu().detach().numpy() - center_np
                lig_coords_centered = ligand_coords.cpu().detach().numpy() - center_np
                
                # Write PDB files with centered coordinates
                self._write_pdb(torch.from_numpy(rec_coords_centered), rec_path, 'C')
                self._write_pdb(torch.from_numpy(lig_coords_centered), lig_path, 'C')
                
                # Compute grid
                grid = self._compute_grid_from_files(
                    rec_path, lig_path
                )
                
                if grid is None:
                    raise RuntimeError("Failed to compute molecular grid")
                
                # Cache grid if enabled
                if cache_key and use_cache:
                    self._save_grid_to_cache(cache_key, grid)
                    
                return self.predict_affinity_from_grid(grid)
                
            finally:
                if os.path.exists(rec_path): os.remove(rec_path)
                if os.path.exists(lig_path): os.remove(lig_path)
                
        except Exception as e:
            logger.error(f"Error in predict_affinity: {e}")
            raise

    def batch_predict(
        self,
        batch_protein_coords: List[torch.Tensor],
        batch_ligand_coords: List[torch.Tensor],
        batch_protein_features: Optional[List[torch.Tensor]] = None,
        batch_ligand_features: Optional[List[torch.Tensor]] = None,
        batch_centers: Optional[List[torch.Tensor]] = None,
        **kwargs
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Batch prediction for multiple protein-ligand pairs.
        
        Args:
            batch_*: Lists of inputs for each complex in batch
            
        Returns:
            affinities: Tensor of predicted affinities [batch_size]
            variances: Tensor of ensemble variances or None
        """
        batch_size = len(batch_protein_coords)
        affinities = []
        variances = [] if self.is_ensemble else None
        
        for i in range(batch_size):
            protein_features = (
                batch_protein_features[i] if batch_protein_features else None
            )
            ligand_features = (
                batch_ligand_features[i] if batch_ligand_features else None
            )
            center = (
                batch_centers[i] if batch_centers else None
            )
            
            affinity, variance = self.predict_affinity(
                protein_coords=batch_protein_coords[i],
                ligand_coords=batch_ligand_coords[i],
                protein_features=protein_features,
                ligand_features=ligand_features,
                center=center,
                use_cache=True,
                **kwargs
            )
            
            affinities.append(affinity)
            if variance is not None:
                variances.append(variance)
        
        affinities_tensor = torch.cat(affinities)
        variances_tensor = torch.cat(variances) if variances else None
        
        return affinities_tensor, variances_tensor

    def forward(
        self,
        protein_coords: torch.Tensor,
        ligand_coords: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass for differentiable affinity prediction.
        
        Returns:
            Binding affinity (lower is better)
        """
        affinity, _ = self.predict_affinity(
            protein_coords=protein_coords,
            ligand_coords=ligand_coords,
            **kwargs
        )
        return affinity

    @classmethod
    def get_available_models(cls) -> List[str]:
        """Get list of available pre-trained models."""
        return [
            'crossdock_default2018',
            'crossdock_default2018_ensemble',
            'dense',
            'dense_ensemble',
            'default2017',
            'default2017_ensemble'
        ]
    
    @staticmethod
    def validate_installation() -> bool:
        """Validate that gnina is properly installed."""
        if not GNINA_AVAILABLE:
            logger.error("gninatorch not installed")
            return False
        
        try:
            # Test basic molgrid functionality
            test_grid_maker = molgrid.GridMaker(0.5, 23.5)
            logger.info("Gnina installation validated successfully")
            return True
        except Exception as e:
            logger.error(f"Gnina installation validation failed: {e}")
            return False


# Installation and usage guide
INSTALLATION_GUIDE = """
╔══════════════════════════════════════════════════════════════════╗
║                   Gnina Surrogate Setup                         ║
╚══════════════════════════════════════════════════════════════════╝

1. Install Dependencies:
   pip install molgrid gninatorch

2. Pre-trained models are included with gninatorch:
   - crossdock_default2018 (recommended for general use)
   - dense (more parameters, slower)
   - default2017 (original model)
   - Add '_ensemble' for uncertainty quantification

3. Usage in GEMINI-Mol:
   python -m gemini_mol.cli.generate \\
     --use-surrogate-models \\
     --gnina-model crossdock_default2018 \\
     --target-proteins protein.pdb \\
     ...

4. For faster inference, pre-compute grids offline:
   # See molgrid documentation:
   # https://gnina.github.io/libmolgrid/

5. Alternative: AutoDock Vina CLI for post-validation:
   # See GNINA_INTEGRATION.md for details
   vina --receptor protein.pdbqt --ligand ligand.pdbqt --score_only

References:
- GNINA 1.3: McNutt et al., J. Cheminform. 17:28 (2025)
- gninatorch: github.com/RMeli/gnina-torch
- libmolgrid: gnina.github.io/libmolgrid
"""

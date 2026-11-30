# GEMINI-Mol Visualization Suite

A comprehensive visualization toolkit for molecular generation and drug discovery research, designed to meet Nature journal standards for publication-quality figures.

## 🎯 Overview

This visualization suite provides state-of-the-art tools for creating publication-ready figures for GEMINI-Mol research, including:

- **Nature Journal Standards**: All figures meet the high standards of Nature journals
- **Comprehensive Analysis**: Complete visualization coverage for molecular generation research
- **Publication Ready**: High-resolution outputs suitable for journal submission
- **Modular Design**: Use individual components or complete suites as needed

## 🚀 Quick Start

### Basic Usage

```python
from gemini_mol.visualization import MasterVisualizer

# Initialize the master visualizer
visualizer = MasterVisualizer("output_figures")

# Generate complete analysis
paths = visualizer.generate_complete_analysis(evaluation_data)
```

### Publication-Ready Figures

```python
from gemini_mol.visualization import create_publication_ready_suite

# Generate publication-ready figures
paths = create_publication_ready_suite(research_data, "publication_figures")
```

## 📊 Visualization Components

### 1. Nature Visualizer (`nature_visualizer.py`)
Core visualization framework with Nature journal standards:
- Multi-panel figure layouts
- Performance comparison charts
- Molecular property distributions
- Training convergence analysis
- Statistical summaries

### 2. Molecular Renderer (`molecular_renderer.py`)
Advanced molecular structure visualization:
- 3D molecular structure rendering
- Protein-ligand complex visualization
- 2D molecular diagrams
- Pharmacophore visualization
- Binding site analysis

### 3. Performance Analyzer (`performance_analyzer.py`)
Comprehensive performance analysis:
- Model comparison radar charts
- Performance heatmaps
- Statistical significance testing
- ROC and PR curves
- Computational efficiency analysis

### 4. Drug Discovery Analyzer (`drug_discovery_analyzer.py`)
Specialized drug discovery visualizations:
- Drug-likeness assessment
- Multi-target analysis
- ADMET property visualization
- Chemical space analysis

### 5. Training Analyzer (`training_analyzer.py`)
Training and model architecture analysis:
- Training convergence plots
- Model architecture diagrams
- Parameter distribution analysis
- Gradient flow analysis
- Loss landscape visualization

### 6. Publication Generator (`publication_generator.py`)
Publication-ready figure assembly:
- Main figure composition
- Supplementary figure generation
- Figure legends
- Complete publication packages

### 7. Master Visualizer (`master_visualizer.py`)
Unified interface for all visualization capabilities:
- Complete analysis generation
- Publication-ready figure creation
- Custom analysis configuration
- Comprehensive reporting

## 🎨 Design Standards

### Color Palette
- **Primary**: Nature Blue (#1f77b4)
- **Secondary**: Nature Orange (#ff7f0e)
- **Accent**: Nature Green (#2ca02c)
- **Warning**: Nature Red (#d62728)
- **Neutral**: Nature Purple (#9467bd)

### Typography
- **Font Family**: Arial
- **Font Size**: 12pt (body), 14pt (titles), 16pt (figure titles)
- **Font Weight**: Normal (body), Bold (titles)

### Output Specifications
- **Resolution**: 300 DPI
- **Formats**: PNG (raster), PDF (vector)
- **Color Space**: RGB
- **Compression**: Lossless

## 📈 Usage Examples

### Complete Analysis

```python
from gemini_mol.visualization import create_comprehensive_visualization_suite

# Prepare evaluation data
evaluation_data = {
    'nature_data': {
        'performance_comparison': {
            'GEMINI-Mol': [0.95, 0.94, 0.89, 0.82],
            'GraphVAE': [0.87, 0.91, 0.84, 0.76],
            'JT-VAE': [0.92, 0.88, 0.86, 0.79],
            'MolGAN': [0.78, 0.85, 0.82, 0.71]
        }
    },
    'molecular_data': {
        'molecules': [
            {
                'coordinates': np.random.rand(20, 3) * 10,
                'atom_types': ['C'] * 15 + ['N'] * 3 + ['O'] * 2,
                'bonds': [(i, i+1) for i in range(19)],
                'name': 'Sample Molecule 1'
            }
        ]
    }
}

# Generate complete visualization suite
paths = create_comprehensive_visualization_suite(evaluation_data)
```

### Individual Components

```python
from gemini_mol.visualization import NatureVisualizer, MolecularRenderer

# Use individual visualizers
nature_viz = NatureVisualizer("nature_figures")
molecular_viz = MolecularRenderer("molecular_figures")

# Generate specific visualizations
nature_paths = nature_viz.generate_all_figures(nature_data)
molecular_paths = molecular_viz.create_molecular_visualization_suite(molecular_data)
```

### Custom Analysis

```python
from gemini_mol.visualization import MasterVisualizer

# Configure custom analysis
analysis_config = {
    'nature_visualizations': {'enabled': True, 'data': nature_data},
    'molecular_visualizations': {'enabled': True, 'data': molecular_data},
    'performance_analysis': {'enabled': False},
    'drug_discovery_analysis': {'enabled': True, 'data': drug_data}
}

# Generate custom analysis
visualizer = MasterVisualizer("custom_figures")
paths = visualizer.generate_custom_analysis(analysis_config)
```

## 📋 Data Requirements

### Nature Visualizer Data
```python
nature_data = {
    'performance_comparison': {
        'Model1': [metric1, metric2, metric3, metric4],
        'Model2': [metric1, metric2, metric3, metric4]
    },
    'molecular_properties': {
        'molecular_weight': [list_of_weights],
        'logp': [list_of_logp_values],
        'tpsa': [list_of_tpsa_values]
    }
}
```

### Molecular Renderer Data
```python
molecular_data = {
    'molecules': [
        {
            'coordinates': np.array([[x, y, z], ...]),  # Nx3 array
            'atom_types': ['C', 'N', 'O', ...],        # List of atom types
            'bonds': [(i, j, bond_type), ...],         # List of bonds
            'name': 'Molecule Name'
        }
    ]
}
```

### Performance Analyzer Data
```python
performance_data = {
    'model_metrics': {
        'Model1': {'validity': 0.95, 'uniqueness': 0.94, 'novelty': 0.89},
        'Model2': {'validity': 0.87, 'uniqueness': 0.91, 'novelty': 0.84}
    },
    'model_results': {
        'Model1': [list_of_performance_values],
        'Model2': [list_of_performance_values]
    }
}
```

## 🔧 Configuration

### Output Directory Structure
```
output_figures/
├── nature_figures/
├── molecular_figures/
├── performance_figures/
├── drug_discovery_figures/
├── training_figures/
└── publication_figures/
```

### Figure Naming Convention
- **Main Figures**: `{analysis_name}_main.png/pdf`
- **Supplementary Figures**: `{analysis_name}_supplementary.png/pdf`
- **Individual Figures**: `{figure_type}_{timestamp}.png/pdf`

## 📚 Best Practices

### 1. Data Preparation
- Ensure data is properly formatted and validated
- Use consistent naming conventions
- Include appropriate metadata

### 2. Figure Design
- Follow Nature journal guidelines
- Use consistent color schemes
- Include proper legends and annotations
- Maintain high resolution (300 DPI)

### 3. File Organization
- Use descriptive directory names
- Include timestamps for version control
- Generate comprehensive summaries

### 4. Quality Assurance
- Verify all figures meet publication standards
- Check color consistency across figures
- Ensure proper legends and annotations
- Validate file formats and resolution

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure all dependencies are installed
2. **Memory Issues**: Reduce data size or use chunked processing
3. **Font Issues**: Install required fonts (Arial)
4. **Output Issues**: Check directory permissions

### Dependencies
- matplotlib >= 3.5.0
- seaborn >= 0.11.0
- numpy >= 1.21.0
- pandas >= 1.3.0
- scipy >= 1.7.0
- scikit-learn >= 1.0.0
- rdkit (optional, for molecular visualization)
- PIL (optional, for image processing)

## 📄 License

This visualization suite is part of the GEMINI-Mol project and follows the same licensing terms.

## 🤝 Contributing

Contributions are welcome! Please follow the established coding standards and include appropriate tests for new features.

## 📞 Support

For questions and support, please refer to the main GEMINI-Mol documentation or open an issue on the project repository.

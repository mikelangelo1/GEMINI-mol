"""
Common utilities for GEMINI-Mol.

This module provides shared utility functions that are used across multiple
parts of the codebase to eliminate DRY violations and ensure consistent behavior.
"""

import os
import json
import logging
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from datetime import datetime
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


class VisualizationUtils:
    """Utilities for creating consistent visualizations across the codebase."""
    
    @staticmethod
    def setup_publication_style():
        """Setup matplotlib style for publication-quality plots."""
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.size'] = 12
        plt.rcParams['axes.titlesize'] = 14
        plt.rcParams['axes.labelsize'] = 12
        plt.rcParams['xtick.labelsize'] = 10
        plt.rcParams['ytick.labelsize'] = 10
        plt.rcParams['legend.fontsize'] = 10
    
    @staticmethod
    def setup_basic_style():
        """Setup basic matplotlib style for simple plots."""
        plt.style.use('seaborn-v0_8-whitegrid')
        plt.rcParams['figure.dpi'] = 300
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.size'] = 12
    
    @staticmethod
    def save_figure(fig, filepath: Union[str, Path], dpi: int = 300, 
                   save_pdf: bool = True, save_png: bool = True):
        """
        Save matplotlib figure in multiple formats.
        
        Args:
            fig: Matplotlib figure object
            filepath: Output file path (without extension)
            dpi: Figure DPI
            save_pdf: Whether to save as PDF
            save_png: Whether to save as PNG
        """
        filepath = Path(filepath)
        
        if save_png:
            fig.savefig(filepath.with_suffix('.png'), dpi=dpi, bbox_inches='tight')
            logger.info(f"Figure saved as PNG: {filepath.with_suffix('.png')}")
        
        if save_pdf:
            try:
                fig.savefig(filepath.with_suffix('.pdf'), bbox_inches='tight')
                logger.info(f"Figure saved as PDF: {filepath.with_suffix('.pdf')}")
            except Exception as e:
                logger.warning(f"Could not save PDF: {e}")
        
        plt.close(fig)
    
    @staticmethod
    def create_multi_panel_figure(rows: int, cols: int, figsize: tuple = (15, 12)):
        """
        Create a multi-panel figure with consistent styling.
        
        Args:
            rows: Number of rows
            cols: Number of columns
            figsize: Figure size tuple
            
        Returns:
            Tuple of (figure, axes)
        """
        fig, axes = plt.subplots(rows, cols, figsize=figsize)
        
        # Handle single subplot case
        if rows == 1 and cols == 1:
            axes = np.array([axes])
        elif rows == 1 or cols == 1:
            axes = axes.reshape(-1)
        
        return fig, axes
    
    @staticmethod
    def add_histogram(ax, data: List[float], title: str, xlabel: str, 
                     color: str = 'skyblue', bins: int = 20, 
                     threshold: Optional[float] = None, threshold_label: str = "Threshold"):
        """
        Add a histogram to an axis with consistent styling.
        
        Args:
            ax: Matplotlib axis
            data: Data to plot
            title: Plot title
            xlabel: X-axis label
            color: Histogram color
            bins: Number of bins
            threshold: Optional threshold line
            threshold_label: Threshold line label
        """
        ax.hist(data, bins=bins, alpha=0.7, color=color, edgecolor='black')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Frequency')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        if threshold is not None:
            ax.axvline(threshold, color='red', linestyle='--', label=threshold_label)
            ax.legend()
    
    @staticmethod
    def add_scatter_plot(ax, x_data: List[float], y_data: List[float], 
                        title: str, xlabel: str, ylabel: str,
                        c_data: Optional[List[float]] = None, cmap: str = 'viridis',
                        alpha: float = 0.6):
        """
        Add a scatter plot to an axis with consistent styling.
        
        Args:
            ax: Matplotlib axis
            x_data: X-axis data
            y_data: Y-axis data
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            c_data: Optional color data
            cmap: Color map
            alpha: Transparency
        """
        if c_data is not None:
            scatter = ax.scatter(x_data, y_data, c=c_data, cmap=cmap, alpha=alpha)
            plt.colorbar(scatter, ax=ax)
        else:
            ax.scatter(x_data, y_data, alpha=alpha)
        
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)


class FileUtils:
    """Utilities for file and directory operations."""
    
    @staticmethod
    def create_output_directories(output_dir: Union[str, Path], 
                                subdirs: Optional[List[str]] = None) -> Path:
        """
        Create output directory structure.
        
        Args:
            output_dir: Base output directory
            subdirs: List of subdirectories to create
            
        Returns:
            Path to created directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if subdirs is None:
            subdirs = ["figures", "data", "molecules", "tables", "metrics"]
        
        for subdir in subdirs:
            (output_path / subdir).mkdir(exist_ok=True)
        
        logger.info(f"Output directories created: {output_path}")
        return output_path
    
    @staticmethod
    def save_json_data(data: Dict[str, Any], filepath: Union[str, Path], 
                      indent: int = 2, default_converter=None):
        """
        Save data to JSON file with error handling.
        
        Args:
            data: Data to save
            filepath: Output file path
            indent: JSON indentation
            default_converter: Custom converter for non-serializable objects
        """
        filepath = Path(filepath)
        
        try:
            with open(filepath, 'w') as f:
                if default_converter:
                    json.dump(data, f, indent=indent, default=default_converter)
                else:
                    json.dump(data, f, indent=indent, default=str)
            logger.info(f"Data saved to: {filepath}")
        except Exception as e:
            logger.error(f"Failed to save data to {filepath}: {e}")
            raise
    
    @staticmethod
    def load_json_data(filepath: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """
        Load data from JSON file with error handling.
        
        Args:
            filepath: Input file path
            
        Returns:
            Loaded data or None if failed
        """
        filepath = Path(filepath)
        
        try:
            with open(filepath, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load data from {filepath}: {e}")
            return None
    
    @staticmethod
    def ensure_directory_exists(filepath: Union[str, Path]) -> Path:
        """
        Ensure the directory for a filepath exists.
        
        Args:
            filepath: File path
            
        Returns:
            Path object
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        return filepath


class DataUtils:
    """Utilities for data processing and validation."""
    
    @staticmethod
    def validate_numeric_data(data: List[float], name: str = "data") -> bool:
        """
        Validate that data contains only numeric values.
        
        Args:
            data: Data to validate
            name: Data name for error messages
            
        Returns:
            True if valid, False otherwise
        """
        if not data:
            logger.warning(f"Empty {name} list")
            return False
        
        try:
            numeric_data = [float(x) for x in data if x is not None]
            if len(numeric_data) != len(data):
                logger.warning(f"Some values in {name} are not numeric")
                return False
            return True
        except (ValueError, TypeError):
            logger.error(f"Non-numeric values found in {name}")
            return False
    
    @staticmethod
    def calculate_statistics(data: List[float], name: str = "data") -> Dict[str, float]:
        """
        Calculate basic statistics for numeric data.
        
        Args:
            data: Numeric data
            name: Data name for logging
            
        Returns:
            Dictionary with statistics
        """
        if not DataUtils.validate_numeric_data(data, name):
            return {}
        
        data_array = np.array(data)
        
        stats = {
            'count': len(data_array),
            'mean': float(np.mean(data_array)),
            'std': float(np.std(data_array)),
            'min': float(np.min(data_array)),
            'max': float(np.max(data_array)),
            'median': float(np.median(data_array))
        }
        
        logger.info(f"{name} statistics: {stats}")
        return stats
    
    @staticmethod
    def safe_convert_to_tensor(data: Any, device: Optional[torch.device] = None) -> Optional[torch.Tensor]:
        """
        Safely convert data to PyTorch tensor.
        
        Args:
            data: Data to convert
            device: Target device
            
        Returns:
            Tensor or None if conversion fails
        """
        try:
            if isinstance(data, torch.Tensor):
                tensor = data
            elif isinstance(data, (list, tuple)):
                tensor = torch.tensor(data, dtype=torch.float32)
            elif isinstance(data, np.ndarray):
                tensor = torch.from_numpy(data).float()
            else:
                logger.error(f"Cannot convert {type(data)} to tensor")
                return None
            
            if device is not None:
                tensor = tensor.to(device)
            
            return tensor
        except Exception as e:
            logger.error(f"Failed to convert data to tensor: {e}")
            return None


class ReportUtils:
    """Utilities for generating reports and summaries."""
    
    @staticmethod
    def create_markdown_report(title: str, sections: Dict[str, str], 
                             output_path: Union[str, Path]) -> Path:
        """
        Create a markdown report with consistent formatting.
        
        Args:
            title: Report title
            sections: Dictionary of section titles and content
            output_path: Output file path
            
        Returns:
            Path to created report
        """
        output_path = Path(output_path)
        
        report = f"""# {title}

## Summary

Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

"""
        
        for section_title, content in sections.items():
            report += f"## {section_title}\n\n{content}\n\n"
        
        with open(output_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Report saved to: {output_path}")
        return output_path
    
    @staticmethod
    def format_metric_summary(metrics: Dict[str, Any]) -> str:
        """
        Format metrics into a readable summary.
        
        Args:
            metrics: Dictionary of metrics
            
        Returns:
            Formatted summary string
        """
        summary = ""
        
        for key, value in metrics.items():
            if isinstance(value, dict):
                summary += f"### {key.replace('_', ' ').title()}\n"
                for subkey, subvalue in value.items():
                    if isinstance(subvalue, float):
                        summary += f"- **{subkey}**: {subvalue:.3f}\n"
                    else:
                        summary += f"- **{subkey}**: {subvalue}\n"
                summary += "\n"
            elif isinstance(value, float):
                summary += f"- **{key}**: {value:.3f}\n"
            else:
                summary += f"- **{key}**: {value}\n"
        
        return summary
    
    @staticmethod
    def create_table_data(data: Dict[str, List[float]], 
                         row_names: Optional[List[str]] = None) -> str:
        """
        Create markdown table from data.
        
        Args:
            data: Dictionary with column names and data
            row_names: Optional row names
            
        Returns:
            Markdown table string
        """
        if not data:
            return ""
        
        # Get column names
        columns = list(data.keys())
        
        # Create header
        table = "| " + " | ".join(columns) + " |\n"
        table += "|" + "|".join(["---"] * len(columns)) + "|\n"
        
        # Get number of rows
        num_rows = len(next(iter(data.values())))
        
        # Add data rows
        for i in range(num_rows):
            row_data = []
            for col in columns:
                value = data[col][i]
                if isinstance(value, float):
                    row_data.append(f"{value:.3f}")
                else:
                    row_data.append(str(value))
            
            table += "| " + " | ".join(row_data) + " |\n"
        
        return table


class ValidationUtils:
    """Utilities for data and configuration validation."""
    
    @staticmethod
    def validate_file_exists(filepath: Union[str, Path], file_type: str = "file") -> bool:
        """
        Validate that a file exists.
        
        Args:
            filepath: File path to validate
            file_type: Type of file for error messages
            
        Returns:
            True if file exists, False otherwise
        """
        filepath = Path(filepath)
        if not filepath.exists():
            logger.error(f"{file_type.capitalize()} not found: {filepath}")
            return False
        return True
    
    @staticmethod
    def validate_directory_exists(dirpath: Union[str, Path], dir_type: str = "directory") -> bool:
        """
        Validate that a directory exists.
        
        Args:
            dirpath: Directory path to validate
            dir_type: Type of directory for error messages
            
        Returns:
            True if directory exists, False otherwise
        """
        dirpath = Path(dirpath)
        if not dirpath.exists():
            logger.error(f"{dir_type.capitalize()} not found: {dirpath}")
            return False
        if not dirpath.is_dir():
            logger.error(f"Path is not a directory: {dirpath}")
            return False
        return True
    
    @staticmethod
    def validate_model_loaded(model: Any, model_name: str = "model") -> bool:
        """
        Validate that a model is loaded and ready.
        
        Args:
            model: Model object to validate
            model_name: Model name for error messages
            
        Returns:
            True if model is valid, False otherwise
        """
        if model is None:
            logger.error(f"{model_name.capitalize()} not loaded")
            return False
        
        if not hasattr(model, 'parameters'):
            logger.error(f"{model_name.capitalize()} is not a valid PyTorch model")
            return False
        
        return True


# Convenience functions for backward compatibility
def setup_matplotlib_style():
    """Setup matplotlib style for all plots."""
    VisualizationUtils.setup_publication_style()


def create_output_directories(output_dir: str, subdirs: Optional[List[str]] = None) -> Path:
    """Create output directory structure."""
    return FileUtils.create_output_directories(output_dir, subdirs)


def save_json_data(data: Dict[str, Any], filepath: Union[str, Path], 
                  indent: int = 2, default_converter=None):
    """Save data to JSON file with error handling."""
    return FileUtils.save_json_data(data, filepath, indent, default_converter)


def load_json_data(filepath: Union[str, Path]) -> Optional[Dict[str, Any]]:
    """Load data from JSON file with error handling."""
    return FileUtils.load_json_data(filepath)


def calculate_statistics(data: List[float], name: str = "data") -> Dict[str, float]:
    """Calculate basic statistics for numeric data."""
    return DataUtils.calculate_statistics(data, name)


def validate_file_exists(filepath: Union[str, Path], file_type: str = "file") -> bool:
    """Validate that a file exists."""
    return ValidationUtils.validate_file_exists(filepath, file_type)


def validate_model_loaded(model: Any, model_name: str = "model") -> bool:
    """Validate that a model is loaded and ready."""
    return ValidationUtils.validate_model_loaded(model, model_name)

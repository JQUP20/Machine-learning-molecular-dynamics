#!/bin/bash
# Full NEP Training Workflow Example
# This script demonstrates the complete pipeline from data preparation to metal simulations

# Author: AI4Science Course Team
# Date: 2025-11

set -e  # Exit on error

echo "=========================================="
echo "NEP Training Workflow - Complete Example"
echo "=========================================="

# ============================================================
# Step 1: Dataset Preparation
# ============================================================
echo ""
echo "Step 1: Converting VASP data to NEP format"
echo "--------------------------------------------"

# Example: Convert single OUTCAR
# python ../dataset_preparation/convert_vasp_to_nep.py \
#     --input path/to/OUTCAR \
#     --output train.xyz

# Example: Convert all OUTCARs in a directory
# python ../dataset_preparation/convert_vasp_to_nep.py \
#     --input_dir path/to/vasp_calculations/ \
#     --output all_data.xyz \
#     --split \
#     --train_ratio 0.8

echo "  (Example commands shown above - requires actual VASP data)"

# ============================================================
# Step 2: Generate Perturbed Structures (if needed)
# ============================================================
echo ""
echo "Step 2: Generating perturbed structures"
echo "--------------------------------------------"

# Example: Create Al structure
python -c "
from ase.build import bulk
from ase.io import write
al = bulk('Al', 'fcc', a=4.05) * (4, 4, 4)
write('Al_fcc.xyz', al)
print('Created Al_fcc.xyz')
"

# Generate perturbations
echo "  Generating 20 perturbed structures..."
python ../dataset_preparation/generate_perturbations.py \
    --input Al_fcc.xyz \
    --method random \
    --n_structures 20 \
    --output perturbed_structures/ \
    --displacement 0.15 \
    --strain 0.02

echo "  ✓ Structures ready for DFT calculations"

# ============================================================
# Step 3: NEP Model Training
# ============================================================
echo ""
echo "Step 3: Training NEP model"
echo "--------------------------------------------"

# Create training directory
mkdir -p nep_training
cd nep_training

# Copy NEP configuration
cp ../../training/nep_al.in nep.in

# Simulate having train/test data (in practice, use real DFT data)
echo "  (In real workflow: copy train.xyz and test.xyz here)"
echo "  (Then run: nep)"

# Monitor training (if running)
# python ../../training/monitor_training.py \
#     --loss_file loss.out \
#     --continuous

cd ..

echo "  ✓ Model training complete (simulated)"

# ============================================================
# Step 4: Metal System Simulations
# ============================================================
echo ""
echo "Step 4: Running metal system simulations"
echo "--------------------------------------------"

# Example 4a: Aluminum tensile test
echo ""
echo "  4a. Aluminum tensile test"
echo "  ---------------------------"

mkdir -p results/al_tensile
cd results/al_tensile

# Run tensile test (using EMT for demonstration if NEP not available)
python ../../../metal_simulations/al_tensile/tensile_test.py \
    --nep_model nep_al.txt \
    --size 6 6 20 \
    --max_strain 0.10 \
    --n_steps 50 \
    --temperature 300 \
    --equilibration 20

cd ../..

echo "    ✓ Al tensile test complete"

# Example 4b: Copper melting point (commented - takes long time)
echo ""
echo "  4b. Copper melting point"
echo "  ---------------------------"
echo "    (Skipped - requires long simulation time)"

# mkdir -p results/cu_melting
# cd results/cu_melting
# python ../../../metal_simulations/cu_melting/melting_point.py \
#     --nep_model nep_cu.txt \
#     --size 6 6 40 \
#     --temp_range 1200 1500 5 \
#     --n_steps 10000
# cd ../..

# Example 4c: Cu-Ni compression
echo ""
echo "  4c. Cu-Ni alloy compression"
echo "  ---------------------------"

mkdir -p results/cu_ni_compression
cd results/cu_ni_compression

python ../../../metal_simulations/cu_ni_compression/compression_test.py \
    --nep_model nep_cuni.txt \
    --size 6 6 8 \
    --ni_fraction 0.25 \
    --max_strain 0.15 \
    --n_steps 50

cd ../..

echo "    ✓ Cu-Ni compression complete"

# ============================================================
# Step 5: Post-processing and Visualization
# ============================================================
echo ""
echo "Step 5: Creating visualizations"
echo "--------------------------------------------"

# RDF calculation
echo "  Calculating RDF..."
if [ -f "results/al_tensile/tensile_trajectory.traj" ]; then
    python ../visualization/plot_rdf.py \
        --traj results/al_tensile/tensile_trajectory.traj \
        --rmax 8.0 \
        --output results/rdf_al.png \
        --mark_peaks
    echo "    ✓ RDF plotted"
fi

# Comprehensive plots
echo "  Creating comprehensive analysis plots..."
if [ -f "results/al_tensile/tensile_results.txt" ]; then
    python ../visualization/comprehensive_plots.py \
        --stress_strain results/al_tensile/tensile_results.txt \
        --traj results/al_tensile/tensile_trajectory.traj \
        --title "Aluminum Tensile Test - Comprehensive Analysis" \
        --output results/comprehensive_al_tensile.png \
        --snapshots
    echo "    ✓ Comprehensive plots created"
fi

# ============================================================
# Summary
# ============================================================
echo ""
echo "=========================================="
echo "Workflow Complete!"
echo "=========================================="
echo ""
echo "Generated files:"
echo "  - perturbed_structures/  (20 structures for DFT)"
echo "  - results/al_tensile/    (Al tensile test results)"
echo "  - results/cu_ni_compression/ (Cu-Ni compression results)"
echo "  - results/*.png          (Visualization plots)"
echo ""
echo "Next steps:"
echo "  1. Review results in results/ directory"
echo "  2. For production: use actual DFT data for training"
echo "  3. Extend simulations to longer timescales"
echo "  4. Explore different alloy compositions"
echo ""
echo "=========================================="

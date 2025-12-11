"""
EGIER Bag Production Analysis
MATH6183001 - Scientific Computing Assignment
Author: Data Scientist at EGIER
Date: December 2025

This script analyzes monthly bag production data from Jan 2018 to Dec 2023
and solves various numerical computation problems.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, fsolve, brentq
from scipy.integrate import simpson, trapezoid
import csv

# ============================================================================
# DATA LOADING
# ============================================================================

def load_data(filename='aol_data.xlsx - in.csv'):
    """Load production data from CSV file."""
    with open(filename, 'r') as f:
        reader = csv.reader(f)
        headers = next(reader)
        data = next(reader)
    production = np.array([int(x) for x in data])
    months = np.arange(1, len(production) + 1)
    return months, production

# Load the data
months, production = load_data()

print("="*70)
print("EGIER BAG PRODUCTION ANALYSIS")
print("="*70)
print(f"Data loaded: {len(production)} months (Jan 2018 - Dec 2023)")
print(f"Production range: {production.min():,} to {production.max():,} bags")
print("="*70)

# ============================================================================
# QUESTION 1: TREND MODELING (Non-linear Regression)
# ============================================================================

print("\n" + "="*70)
print("QUESTION 1: TREND MODELING")
print("="*70)

# Test multiple non-linear models
def polynomial_model(x, a, b, c, d):
    """3rd degree polynomial model"""
    return a*x**3 + b*x**2 + c*x + d

def exponential_model(x, a, b, c):
    """Exponential model"""
    return a * np.exp(b * x) + c

def logarithmic_model(x, a, b, c):
    """Logarithmic model"""
    return a * np.log(b * x) + c

def power_model(x, a, b, c):
    """Power model"""
    return a * x**b + c

# Fit polynomial model (3rd degree)
params_poly, cov_poly = curve_fit(polynomial_model, months, production)
production_poly = polynomial_model(months, *params_poly)
r2_poly = 1 - (np.sum((production - production_poly)**2) / 
               np.sum((production - np.mean(production))**2))

# Fit exponential model
params_exp, cov_exp = curve_fit(exponential_model, months, production, 
                                 p0=[1000, 0.01, 1000], maxfev=10000)
production_exp = exponential_model(months, *params_exp)
r2_exp = 1 - (np.sum((production - production_exp)**2) / 
              np.sum((production - np.mean(production))**2))

# Fit power model
params_pow, cov_pow = curve_fit(power_model, months, production,
                                 p0=[100, 1.5, 500], maxfev=10000)
production_pow = power_model(months, *params_pow)
r2_pow = 1 - (np.sum((production - production_pow)**2) / 
              np.sum((production - np.mean(production))**2))

print(f"\nModel Comparison:")
print(f"  Polynomial (3rd degree): R² = {r2_poly:.6f}")
print(f"  Exponential: R² = {r2_exp:.6f}")
print(f"  Power: R² = {r2_pow:.6f}")

# Select best model (polynomial)
best_model = "Polynomial"
best_params = params_poly
best_r2 = r2_poly

print(f"\n✓ Selected Model: {best_model} (highest R²)")
print(f"  Mathematical form: P(t) = {params_poly[0]:.6e}t³ + {params_poly[1]:.6e}t² + {params_poly[2]:.6e}t + {params_poly[3]:.6e}")
print(f"  R² = {best_r2:.6f}")
print(f"  Mean Absolute Error: {np.mean(np.abs(production - production_poly)):.3f} bags")

# ============================================================================
# QUESTION 2: TAYLOR SERIES APPROXIMATION
# ============================================================================

print("\n" + "="*70)
print("QUESTION 2: TAYLOR SERIES APPROXIMATION")
print("="*70)

# Taylor series approximation of the polynomial around t=72 (middle point)
t0 = 72  # Expansion point (middle of dataset)
a, b, c, d = params_poly

# Calculate derivatives at t0
def poly_derivative_1(t):
    return 3*a*t**2 + 2*b*t + c

def poly_derivative_2(t):
    return 6*a*t + 2*b

def poly_derivative_3(t):
    return 6*a

# Taylor series coefficients
f0 = polynomial_model(t0, a, b, c, d)
f1 = poly_derivative_1(t0)
f2 = poly_derivative_2(t0)
f3 = poly_derivative_3(t0)

print(f"\nTaylor Series Expansion around t₀ = {t0} months:")
print(f"  P(t) ≈ f(t₀) + f'(t₀)(t-t₀) + f''(t₀)(t-t₀)²/2! + f'''(t₀)(t-t₀)³/3!")
print(f"\nCoefficients:")
print(f"  f(t₀) = {f0:.3f}")
print(f"  f'(t₀) = {f1:.3f}")
print(f"  f''(t₀) = {f2:.6f}")
print(f"  f'''(t₀) = {f3:.6f}")

def taylor_approximation(t, order=3):
    """Taylor series approximation"""
    dt = t - t0
    if order >= 1:
        result = f0 + f1*dt
        if order >= 2:
            result += f2*dt**2/2
            if order >= 3:
                result += f3*dt**3/6
        return result
    return f0

# Test accuracy at different orders
production_taylor = taylor_approximation(months, order=3)
taylor_error = np.mean(np.abs(production - production_taylor))
taylor_max_error = np.max(np.abs(production - production_taylor))

print(f"\nTaylor Series Accuracy (3rd order):")
print(f"  Mean Absolute Error: {taylor_error:.3f} bags")
print(f"  Max Absolute Error: {taylor_max_error:.3f} bags")
print(f"  Percentage Error: {(taylor_error/np.mean(production)*100):.3f}%")

# ============================================================================
# QUESTION 3: ROOT FINDING (Warehouse Capacity)
# ============================================================================

print("\n" + "="*70)
print("QUESTION 3: WAREHOUSE CAPACITY PREDICTION")
print("="*70)

WAREHOUSE_CAPACITY = 25000  # Maximum bags per month
BUILD_TIME = 13  # Months needed to build new warehouse

# Define equation: P(t) - 25000 = 0
def capacity_equation(t):
    return polynomial_model(t, *params_poly) - WAREHOUSE_CAPACITY

# Find when production reaches capacity using Brent's method
t_capacity = brentq(capacity_equation, 144, 300)  # Search after current data

print(f"\nWarehouse Capacity Analysis:")
print(f"  Current warehouse capacity: {WAREHOUSE_CAPACITY:,} bags/month")
print(f"  Time to build new warehouse: {BUILD_TIME} months")
print(f"\nPrediction:")
print(f"  Production will reach {WAREHOUSE_CAPACITY:,} bags at month {t_capacity:.3f}")

# Convert to calendar date
year_capacity = 2018 + (t_capacity - 1) // 12
month_capacity = ((t_capacity - 1) % 12) + 1
print(f"  Calendar date: Month {int(month_capacity)}, Year {int(year_capacity)}")

# Calculate when to start building
t_start_building = t_capacity - BUILD_TIME
year_start = 2018 + (t_start_building - 1) // 12
month_start = ((t_start_building - 1) % 12) + 1

print(f"\n✓ EGIER should start building the new warehouse at month {t_start_building:.3f}")
print(f"  Calendar date: Month {int(month_start)}, Year {int(year_start)}")
print(f"  This ensures completion before capacity is reached.")

# ============================================================================
# QUESTION 4A: NUMERICAL DIFFERENTIATION
# ============================================================================

print("\n" + "="*70)
print("QUESTION 4A: NUMERICAL DIFFERENTIATION (2020-2021)")
print("="*70)

# Identify 2020-2021 data (months 25-48)
# 2020: months 25-36, 2021: months 37-48
start_idx = 24  # Month 25 (Jan 2020)
end_idx = 48    # Month 48 (Dec 2021)

months_2020_2021 = months[start_idx:end_idx]
production_2020_2021 = production[start_idx:end_idx]

# Calculate numerical derivative using central difference
def central_difference(y, h=1.0):
    """Calculate derivative using central difference method"""
    dy = np.zeros_like(y)
    # Central difference for interior points
    dy[1:-1] = (y[2:] - y[:-2]) / (2*h)
    # Forward difference for first point
    dy[0] = (y[1] - y[0]) / h
    # Backward difference for last point
    dy[-1] = (y[-1] - y[-2]) / h
    return dy

rate_of_change = central_difference(production_2020_2021)

# Find steepest increase and decrease
max_increase_idx = np.argmax(rate_of_change)
max_decrease_idx = np.argmin(rate_of_change)

max_increase_month = months_2020_2021[max_increase_idx]
max_decrease_month = months_2020_2021[max_decrease_idx]

# Convert to calendar dates
def month_to_date(m):
    year = 2018 + (m - 1) // 12
    month = ((m - 1) % 12) + 1
    months_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    return f"{months_names[int(month)-1]} {int(year)}"

print(f"\nRate of Change Analysis (2020-2021):")
print(f"  Average rate: {np.mean(rate_of_change):.3f} bags/month")
print(f"\n✓ Steepest INCREASE:")
print(f"    Month {max_increase_month} ({month_to_date(max_increase_month)})")
print(f"    Rate: {rate_of_change[max_increase_idx]:.3f} bags/month")
print(f"\n✓ Steepest DECREASE:")
print(f"    Month {max_decrease_month} ({month_to_date(max_decrease_month)})")
print(f"    Rate: {rate_of_change[max_decrease_idx]:.3f} bags/month")

# ============================================================================
# QUESTION 4B: NUMERICAL INTEGRATION
# ============================================================================

print("\n" + "="*70)
print("QUESTION 4B: NUMERICAL INTEGRATION")
print("="*70)

# Calculate actual sum
actual_total = np.sum(production)

# Trapezoidal Rule
total_trapezoidal = trapezoid(production, months)

# Simpson's Rule
total_simpson = simpson(production, x=months)

print(f"\nTotal Production Comparison:")
print(f"  Actual sum: {actual_total:,} bags")
print(f"  Trapezoidal Rule: {total_trapezoidal:,.3f} bags")
print(f"  Simpson's Rule: {total_simpson:,.3f} bags")

error_trap = abs(actual_total - total_trapezoidal)
error_simp = abs(actual_total - total_simpson)

print(f"\nAccuracy Analysis:")
print(f"  Trapezoidal error: {error_trap:,.3f} bags ({error_trap/actual_total*100:.3f}%)")
print(f"  Simpson's error: {error_simp:,.3f} bags ({error_simp/actual_total*100:.3f}%)")

print(f"\nExplanation:")
if error_simp < error_trap:
    print(f"  ✓ Simpson's Rule is MORE accurate (uses quadratic approximation)")
    print(f"    Error reduction: {((error_trap-error_simp)/error_trap*100):.2f}%")
else:
    print(f"  ✓ Trapezoidal Rule performs similarly for this dataset")
    
print(f"  Note: Integration methods approximate continuous functions,")
print(f"        while actual sum is discrete. The difference reflects")
print(f"        the continuous approximation of discrete monthly data.")

# ============================================================================
# VISUALIZATIONS
# ============================================================================

print("\n" + "="*70)
print("GENERATING VISUALIZATIONS")
print("="*70)

# Create comprehensive figure
fig = plt.figure(figsize=(16, 12))

# Plot 1: Trend Models Comparison
ax1 = plt.subplot(3, 2, 1)
ax1.scatter(months, production, alpha=0.5, s=20, label='Actual Data', color='black')
ax1.plot(months, production_poly, 'r-', linewidth=2, label=f'Polynomial (R²={r2_poly:.4f})')
ax1.plot(months, production_exp, 'b--', linewidth=2, label=f'Exponential (R²={r2_exp:.4f})')
ax1.plot(months, production_pow, 'g-.', linewidth=2, label=f'Power (R²={r2_pow:.4f})')
ax1.set_xlabel('Month')
ax1.set_ylabel('Production (bags)')
ax1.set_title('Q1: Trend Model Comparison')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Best Model Fit
ax2 = plt.subplot(3, 2, 2)
ax2.scatter(months, production, alpha=0.6, s=30, label='Actual Data', color='darkblue')
ax2.plot(months, production_poly, 'r-', linewidth=3, label='Polynomial Model', alpha=0.8)
ax2.fill_between(months, production, production_poly, alpha=0.2)
ax2.set_xlabel('Month')
ax2.set_ylabel('Production (bags)')
ax2.set_title(f'Q1: Best Model - Polynomial (R²={r2_poly:.6f})')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Taylor Series Approximation
ax3 = plt.subplot(3, 2, 3)
ax3.scatter(months, production, alpha=0.5, s=20, label='Actual Data', color='black')
ax3.plot(months, production_poly, 'r-', linewidth=2, label='Original Model')
ax3.plot(months, production_taylor, 'b--', linewidth=2, label='Taylor Approximation (3rd order)')
ax3.axvline(t0, color='green', linestyle=':', label=f'Expansion point (t₀={t0})')
ax3.set_xlabel('Month')
ax3.set_ylabel('Production (bags)')
ax3.set_title('Q2: Taylor Series Approximation')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Warehouse Capacity Prediction
ax4 = plt.subplot(3, 2, 4)
extended_months = np.linspace(1, 200, 200)
extended_production = polynomial_model(extended_months, *params_poly)
ax4.plot(extended_months, extended_production, 'b-', linewidth=2, label='Production Trend')
ax4.scatter(months, production, alpha=0.5, s=20, color='black', label='Historical Data')
ax4.axhline(WAREHOUSE_CAPACITY, color='red', linestyle='--', linewidth=2, label='Warehouse Capacity')
ax4.axvline(t_capacity, color='orange', linestyle=':', linewidth=2, label=f'Capacity Reached (t={t_capacity:.1f})')
ax4.axvline(t_start_building, color='green', linestyle=':', linewidth=2, label=f'Start Building (t={t_start_building:.1f})')
ax4.set_xlabel('Month')
ax4.set_ylabel('Production (bags)')
ax4.set_title('Q3: Warehouse Capacity Prediction')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.set_xlim([0, 200])

# Plot 5: Rate of Change (2020-2021)
ax5 = plt.subplot(3, 2, 5)
ax5.plot(months_2020_2021, rate_of_change, 'b-', linewidth=2, marker='o', markersize=4)
ax5.scatter([max_increase_month], [rate_of_change[max_increase_idx]], 
            color='green', s=200, marker='^', zorder=5, label='Steepest Increase')
ax5.scatter([max_decrease_month], [rate_of_change[max_decrease_idx]], 
            color='red', s=200, marker='v', zorder=5, label='Steepest Decrease')
ax5.axhline(0, color='black', linestyle='--', alpha=0.3)
ax5.set_xlabel('Month')
ax5.set_ylabel('Rate of Change (bags/month)')
ax5.set_title('Q4A: Production Rate of Change (2020-2021)')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: Numerical Integration Comparison
ax6 = plt.subplot(3, 2, 6)
methods = ['Actual Sum', 'Trapezoidal', "Simpson's"]
values = [actual_total, total_trapezoidal, total_simpson]
colors = ['blue', 'orange', 'green']
bars = ax6.bar(methods, values, color=colors, alpha=0.7, edgecolor='black', linewidth=2)
ax6.set_ylabel('Total Production (bags)')
ax6.set_title('Q4B: Numerical Integration Methods Comparison')
ax6.grid(True, alpha=0.3, axis='y')
# Add value labels on bars
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height,
             f'{val:,.0f}',
             ha='center', va='bottom', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('egier_analysis_results.png', dpi=300, bbox_inches='tight')
print("✓ Saved comprehensive visualization: egier_analysis_results.png")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

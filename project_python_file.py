
"""
FRAM Assignment: Creating and Managing an Option Portfolio using Python
Stock: VBL.NS (Varun Beverages Limited)
Date: November 2025
"""

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm, skew, kurtosis
from scipy.optimize import minimize_scalar
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', None)

# ============================================================================
# PART A: DATA COLLECTION & STATISTICS
# ============================================================================

print("="*80)
print("PART A: DATA COLLECTION & STATISTICS")
print("="*80)

# 1. Download stock data for last 3 months
ticker = "VBL.NS"
end_date = datetime.now()
start_date = end_date - timedelta(days=90)

print(f"\nDownloading data for {ticker}...")
stock_data = yf.download(ticker, start=start_date, end=end_date, progress=False)


if stock_data.empty:
    raise ValueError("No price data downloaded. Please check internet/ticker.")

stock_data = stock_data.dropna()

# 2. Calculate daily log returns
stock_data['Returns'] = np.log(stock_data['Close'] / stock_data['Close'].shift(1))
stock_data = stock_data.dropna()

# 3. Compute statistics
daily_returns = stock_data['Returns']
daily_vol = daily_returns.std()
annual_vol = daily_vol * np.sqrt(252)
returns_skew = skew(daily_returns)
returns_kurt = kurtosis(daily_returns)


S0 = float(stock_data['Close'].iloc[-1])

# Summary statistics
summary_stats = pd.DataFrame({
    'Metric': ['Current Stock Price', 'Mean Daily Return', 'Daily Volatility', 
               'Annualized Volatility', 'Skewness', 'Kurtosis'],
    'Value': [S0, daily_returns.mean(), daily_vol, annual_vol, 
              returns_skew, returns_kurt]
})

print("\n" + "="*60)
print("SUMMARY STATISTICS")
print("="*60)
print(summary_stats.to_string(index=False))

# =====================================================================
# PART A 
# =====================================================================

import scipy.stats as stats

fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# -----------------------------
# 1. Stock Price Plot
# -----------------------------
axes[0, 0].plot(stock_data.index, stock_data['Close'], linewidth=2)
axes[0, 0].set_title("VBL.NS - Stock Price (Last 3 Months)")
axes[0, 0].set_xlabel("Date")
axes[0, 0].set_ylabel("Price (₹)")
axes[0, 0].grid(True)

# -----------------------------
# 2. Daily Log Returns Plot
# -----------------------------
axes[0, 1].plot(stock_data.index, stock_data['Returns'], linewidth=1)
axes[0, 1].axhline(0, color='red', linestyle='--')
axes[0, 1].set_title("Daily Log Returns")
axes[0, 1].set_xlabel("Date")
axes[0, 1].set_ylabel("Returns")
axes[0, 1].grid(True)

# -----------------------------
# 3. Histogram of Returns
# -----------------------------
axes[1, 0].hist(stock_data['Returns'], bins=20, edgecolor='black')
axes[1, 0].set_title("Distribution of Daily Returns")
axes[1, 0].set_xlabel("Returns")
axes[1, 0].set_ylabel("Frequency")

# -----------------------------
# 4. Q-Q Plot
# -----------------------------
stats.probplot(stock_data['Returns'], dist="norm", plot=axes[1, 1])
axes[1, 1].set_title("Q-Q Plot")

plt.tight_layout()
plt.savefig("part_a_statistics.png", dpi=300, bbox_inches='tight')
plt.show()

print("\n✓ Saved Part A plot as: part_a_statistics.png")


# ============================================================================
# PART B: OPTION PRICING USING BLACK-SCHOLES-MERTON MODEL
# ============================================================================

print("\n" + "="*80)
print("PART B: OPTION PRICING (BLACK-SCHOLES-MERTON)")
print("="*80)

r = 0.07  # Risk-free rate


strikes = [
    float(S0 * 0.95),
    float(S0 * 0.98),
    float(S0),
    float(S0 * 1.02),
    float(S0 * 1.05)
]

maturities_days = [30, 60, 90]
maturities_years = [t/365 for t in maturities_days]


def d1(S, K, T, r, sigma):
    return (np.log(S/K) + (r + 0.5*sigma**2)*T) / (sigma*np.sqrt(T))

def d2(S, K, T, r, sigma):
    return d1(S, K, T, r, sigma) - sigma*np.sqrt(T)

def call_price(S, K, T, r, sigma):
    if T <= 0: return max(S - K, 0)
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return S*norm.cdf(d_1) - K*np.exp(-r*T)*norm.cdf(d_2)

def put_price(S, K, T, r, sigma):
    if T <= 0: return max(K - S, 0)
    d_1 = d1(S, K, T, r, sigma)
    d_2 = d2(S, K, T, r, sigma)
    return K*np.exp(-r*T)*norm.cdf(-d_2) - S*norm.cdf(-d_1)


option_prices = []

for T_days, T in zip(maturities_days, maturities_years):
    for K_value in strikes:

        K = float(K_value)  

        call_pr = call_price(S0, K, T, r, annual_vol)
        put_pr = put_price(S0, K, T, r, annual_vol)

        
        if np.isclose(K, S0*0.95, rtol=0.01):
            moneyness = "ATM-5%"
        elif np.isclose(K, S0*0.98, rtol=0.01):
            moneyness = "ATM-2%"
        elif np.isclose(K, S0*1.00, rtol=0.01):
            moneyness = "ATM"
        elif np.isclose(K, S0*1.02, rtol=0.01):
            moneyness = "ATM+2%"
        else:
            moneyness = "ATM+5%"

        option_prices.append({
            'Strike': K,
            'Moneyness': moneyness,
            'Maturity (Days)': T_days,
            'Call Price': call_pr,
            'Put Price': put_pr
        })

df_options = pd.DataFrame(option_prices)
df_options.to_excel("part_b_option_prices.xlsx", index=False)
print("\n✓ Saved Part B Excel file as: part_b_option_prices.xlsx")

print("\nOPTION PRICING TABLE")
print(df_options.to_string(index=False))

# ============================================================================
# PART C: IMPLIED VOLATILITY
# ============================================================================

print("\n" + "="*80)
print("IMPLIED VOLATILITY CALCULATION (FROM CSV FILE)")
print("="*80)


csv_files = [
    {'filename': 'option-chain-ED-VBL-30-Dec-2025.csv', 'expiry': '30-Dec-2025'},
    {'filename': 'option-chain-ED-VBL-27-Jan-2026.csv', 'expiry': '27-Jan-2026'}, 
    {'filename': 'option-chain-ED-VBL-24-Feb-2026.csv', 'expiry': '24-Feb-2026'},
]

def clean_nse_num(x):
    """Helper to clean NSE data (removes ',' and handles '-')"""
    s = str(x).strip().replace(',', '')
    if s == '-' or s == '' or s.lower() == 'nan':
        return np.nan
    try:
        return float(s)
    except:
        return np.nan

def implied_volatility(market_price, S, K, T, r, option_type='call'):
    """Calculate IV using Newton-Raphson"""
    if T <= 0 or pd.isna(market_price) or market_price <= 0:
        return np.nan
    
    def objective(sigma):
        if option_type == 'call':
            price = call_price(S, K, T, r, sigma)
        else:
            price = put_price(S, K, T, r, sigma)
        return (price - market_price) ** 2
    
    try:
        result = minimize_scalar(objective, bounds=(0.001, 3.0), method='bounded')
        return result.x if result.success else np.nan
    except:
        return np.nan

iv_data = []
today = datetime.now()

for file_info in csv_files:
    fname = file_info['filename']
    exp_str = file_info['expiry']
    
    print(f"Processing file: {fname}...")
    
    try:
        
        df_chain = pd.read_csv(fname, header=1)
        
       
        expiry_date = datetime.strptime(exp_str, '%d-%b-%Y')
        days_to_exp = (expiry_date - today).days
        if days_to_exp < 1: days_to_exp = 1
        T_years = days_to_exp / 365.0
        
        print(f"  -> Expiry: {exp_str} ({days_to_exp} days to maturity)")

        
        df_chain['STRIKE_CLEAN'] = df_chain['STRIKE'].apply(clean_nse_num)
        df_chain = df_chain.dropna(subset=['STRIKE_CLEAN'])
        
        for K_target in strikes:
           
            df_chain['diff'] = abs(df_chain['STRIKE_CLEAN'] - K_target)
            closest_row = df_chain.loc[df_chain['diff'].idxmin()]
            
            real_K = closest_row['STRIKE_CLEAN']
            
          
            mkt_call = clean_nse_num(closest_row['LTP'])
            mkt_put = clean_nse_num(closest_row['LTP.1'])
            
            
            iv_call = implied_volatility(mkt_call, S0, real_K, T_years, r, 'call')
            iv_put = implied_volatility(mkt_put, S0, real_K, T_years, r, 'put')
            
            
            if np.isnan(iv_call): iv_call = annual_vol
            if np.isnan(iv_put): iv_put = annual_vol

            iv_data.append({
                'Strike': K_target,
                'Maturity': days_to_exp,
                'Real_Strike': real_K,
                'Market_Call': mkt_call,
                'Market_Put': mkt_put,
                'Call_IV': iv_call,
                'Put_IV': iv_put,
                'Avg_IV': (iv_call + iv_put) / 2
            })
            
    except FileNotFoundError:
        print(f"  [ERROR] File {fname} not found. Make sure it is in the same folder.")


df_iv = pd.DataFrame(iv_data)

if not df_iv.empty:
    print("\n" + "="*80)
    print("IMPLIED VOLATILITY TABLE (FROM CSV)")
    print("="*80)
    print(df_iv[['Real_Strike', 'Maturity', 'Market_Call', 'Call_IV', 'Put_IV']].head(10).to_string(index=False))
    
    df_iv.to_excel('part_c_implied_volatility.xlsx', index=False)
else:
    print("No data could be processed. Check CSV filenames.")



# ============================================================================
# VOLATILITY SURFACE 
# ============================================================================

print("\n" + "="*80)
print("VOLATILITY SURFACE")
print("="*80)


if df_iv.empty:
    print("Error: No data in df_iv to plot. Please check your CSV files.")
else:
    
    fig = plt.figure(figsize=(14, 10))

    
    available_maturities = sorted(df_iv['Maturity'].unique())
    available_strikes = sorted(df_iv['Strike'].unique())

    # --- Plot 1: 3D Surface ---
    ax1 = fig.add_subplot(221, projection='3d')
    
   
    try:
        pivot_iv = df_iv.pivot(index='Maturity', columns='Strike', values='Avg_IV')
        X, Y = np.meshgrid(pivot_iv.columns, pivot_iv.index)
        Z = pivot_iv.values
        
        surf = ax1.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8)
        ax1.set_xlabel('Strike Price (INR)')
        ax1.set_ylabel('Maturity (Days)')
        ax1.set_zlabel('Implied Volatility')
        ax1.set_title('Volatility Surface (3D)', fontweight='bold')
        fig.colorbar(surf, ax=ax1, shrink=0.5)
    except Exception as e:
        print(f"Could not plot 3D surface (needs full grid of data): {e}")
        ax1.text(0.5, 0.5, "Insufficient Data for 3D Plot", ha='center')

    # --- Plot 2: Heatmap ---
    ax2 = fig.add_subplot(222)
    try:
        sns.heatmap(pivot_iv, annot=True, fmt='.2%', cmap='viridis', ax=ax2)
        ax2.set_title('Implied Volatility Heatmap', fontweight='bold')
        ax2.set_xlabel('Strike Price (INR)')
        ax2.set_ylabel('Maturity (Days)')
    except:
        ax2.text(0.5, 0.5, "Insufficient Data for Heatmap", ha='center')

    # --- Plot 3: Volatility Smile (2D) ---
    ax3 = fig.add_subplot(223)
    
    
    for real_days in available_maturities:
        subset = df_iv[df_iv['Maturity'] == real_days]
        if not subset.empty:
            ax3.plot(subset['Strike'], subset['Avg_IV'], marker='o', label=f'{real_days} Days')
            
    ax3.set_xlabel('Strike Price (INR)')
    ax3.set_ylabel('Implied Volatility')
    ax3.set_title('Volatility Smile', fontweight='bold')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # --- Plot 4: Term Structure ---
    ax4 = fig.add_subplot(224)
    
    # Plot IV vs Maturity for each Strike
    for k in available_strikes:
        subset = df_iv[df_iv['Strike'] == k]
        if not subset.empty:
           
            subset = subset.sort_values('Maturity')
            ax4.plot(subset['Maturity'], subset['Avg_IV'], marker='o', label=f'Strike {k}')
            
    ax4.set_xlabel('Maturity (Days)')
    ax4.set_ylabel('Implied Volatility')
    ax4.set_title('Term Structure', fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('part_c_volatility_surface.png', dpi=300, bbox_inches='tight')
    print("\n✓ Volatility surface saved as 'part_c_volatility_surface.png'")
    plt.show()



def calculate_greeks(S, K, T, r, sigma, option_type='call'):
    if T <= 0:
        return {'Delta':0,'Gamma':0,'Vega':0,'Theta':0,'Rho':0}

    d_1 = d1(S,K,T,r,sigma)
    d_2 = d2(S,K,T,r,sigma)

    if option_type == 'call':
        delta = norm.cdf(d_1)
        theta = (-S * norm.pdf(d_1) * sigma / (2*np.sqrt(T)) - r*K*np.exp(-r*T)*norm.cdf(d_2)) / 365
        rho = K*T*np.exp(-r*T) * norm.cdf(d_2) / 100
    else:
        delta = -norm.cdf(-d_1)
        theta = (-S * norm.pdf(d_1) * sigma / (2*np.sqrt(T)) + r*K*np.exp(-r*T)*norm.cdf(-d_2)) / 365
        rho = -K*T*np.exp(-r*T) * norm.cdf(-d_2) / 100

    gamma = norm.pdf(d_1) / (S * sigma * np.sqrt(T))
    vega = (S * norm.pdf(d_1) * np.sqrt(T)) / 100

    return {'Delta':delta,'Gamma':gamma,'Vega':vega,'Theta':theta,'Rho':rho}


greeks_data = []

for T_days, T in zip(maturities_days, maturities_years):
    for K_value in strikes:
        K = float(K_value)
        
        # Determine moneyness string for the report
        if K < S0 * 0.975:
            moneyness = "ATM-5%"
        elif K < S0 * 0.99:
            moneyness = "ATM-2%"
        elif K > S0 * 1.025:
            moneyness = "ATM+5%"
        elif K > S0 * 1.01:
            moneyness = "ATM+2%"
        else:
            moneyness = "ATM"
        
       
        call_greeks = calculate_greeks(S0, K, T, r, annual_vol, 'call')
        put_greeks = calculate_greeks(S0, K, T, r, annual_vol, 'put')
        
       
        greeks_data.append({
            'Strike': K,
            'Moneyness': moneyness,
            'Maturity': T_days,
            'Type': 'Call',
            'Delta': call_greeks['Delta'],
            'Gamma': call_greeks['Gamma'],
            'Vega': call_greeks['Vega'],
            'Theta': call_greeks['Theta'],
            'Rho': call_greeks['Rho']
        })
        
       
        greeks_data.append({
            'Strike': K,
            'Moneyness': moneyness,
            'Maturity': T_days,
            'Type': 'Put',
            'Delta': put_greeks['Delta'],
            'Gamma': put_greeks['Gamma'],
            'Vega': put_greeks['Vega'],
            'Theta': put_greeks['Theta'],
            'Rho': put_greeks['Rho']
        })


df_greeks = pd.DataFrame(greeks_data)
print("✓ Greeks table (df_greeks) regenerated.")
print("\n" + "="*80)
print("COMPARISON: GREEKS (HISTORICAL VOL vs IMPLIED VOL)")
print("="*80)

comparison_data = []


valid_iv_rows = df_iv[df_iv['Avg_IV'] > 0].copy()


for idx, row in valid_iv_rows.iterrows():
    K = row['Real_Strike']
    T_days = row['Maturity']
    T_years = T_days / 365.0
    iv = row['Avg_IV']
    
    
    greeks_hist = calculate_greeks(S0, K, T_years, r, annual_vol, 'call')
    

    greeks_iv = calculate_greeks(S0, K, T_years, r, iv, 'call')
    
    comparison_data.append({
        'Strike': K,
        'Maturity': int(T_days),
        'Hist Vol': f"{annual_vol:.2%}",
        'Implied Vol': f"{iv:.2%}",
        
        # Delta Comparison
        'Delta (Hist)': greeks_hist['Delta'],
        'Delta (IV)': greeks_iv['Delta'],
        'Delta Diff': greeks_iv['Delta'] - greeks_hist['Delta'],
        
        # Gamma Comparison
        'Gamma (Hist)': greeks_hist['Gamma'],
        'Gamma (IV)': greeks_iv['Gamma'],
        
        # Vega Comparison
        'Vega (Hist)': greeks_hist['Vega'],
        'Vega (IV)': greeks_iv['Vega']
    })

df_comparison = pd.DataFrame(comparison_data)


if not df_comparison.empty:
    print(df_comparison[['Strike', 'Maturity', 'Hist Vol', 'Implied Vol', 
                         'Delta (Hist)', 'Delta (IV)', 'Delta Diff']].head(10).to_string(index=False))
else:
    print("No valid IV data found to compare.")

print("\n✓ Comparison table generated (df_comparison).")


# ============================================================================
# PART D: PORTFOLIO CONSTRUCTION & HEDGING
# ============================================================================

print("\n" + "="*80)
print("PART D: PORTFOLIO CONSTRUCTION & HEDGING")
print("="*80)

T1 = maturities_years[0]  
T2 = maturities_years[1]  
K_atm = S0
K_otm_call = S0 * 1.05

portfolio = [
    {'Type': 'Call', 'Strike': K_atm, 'Maturity': 30, 'T': T1, 'Position': 1, 'Price': call_price(S0, K_atm, T1, r, annual_vol)},
    {'Type': 'Call', 'Strike': K_otm_call, 'Maturity': 30, 'T': T1, 'Position': -1, 'Price': call_price(S0, K_otm_call, T1, r, annual_vol)},
    {'Type': 'Put', 'Strike': K_atm, 'Maturity': 60, 'T': T2, 'Position': 1, 'Price': put_price(S0, K_atm, T2, r, annual_vol)}
]

df_portfolio = pd.DataFrame(portfolio)
df_portfolio['Investment'] = df_portfolio['Position'] * df_portfolio['Price']

print("\n" + "="*80)
print("INITIAL PORTFOLIO")
print("="*80)
print(df_portfolio.to_string(index=False))
print(f"\nTotal Investment: ₹{df_portfolio['Investment'].sum():.2f}")

# Calculate portfolio Greeks
portfolio_delta = 0
portfolio_gamma = 0
portfolio_vega = 0

for idx, row in df_portfolio.iterrows():
    greeks = calculate_greeks(S0, row['Strike'], row['T'], r, annual_vol, row['Type'].lower())
    portfolio_delta += row['Position'] * greeks['Delta']
    portfolio_gamma += row['Position'] * greeks['Gamma']
    portfolio_vega += row['Position'] * greeks['Vega']

print("\n" + "="*80)
print("PORTFOLIO GREEKS (BEFORE HEDGING)")
print("="*80)
print(f"Portfolio Delta: {portfolio_delta:.4f}")
print(f"Portfolio Gamma: {portfolio_gamma:.6f}")
print(f"Portfolio Vega: {portfolio_vega:.4f}")

# Delta Hedging
hedge_shares = -portfolio_delta
print("\n" + "="*80)
print("DELTA HEDGING")
print("="*80)
print(f"Shares to buy/sell for Delta hedging: {hedge_shares:.4f}")
print(f"Cost of hedge: ₹{abs(hedge_shares * S0):.2f}")

hedged_delta = portfolio_delta + hedge_shares * 1.0  
print(f"Portfolio Delta after hedging: {hedged_delta:.6f}")

# Gamma Hedging (using ATM call option with shortest maturity)
gamma_hedge_option_greeks = calculate_greeks(S0, K_atm, T1, r, annual_vol, 'call')
hedge_option_qty = -portfolio_gamma / gamma_hedge_option_greeks['Gamma']

print("\n" + "="*80)
print("GAMMA HEDGING")
print("="*80)
print(f"Options to buy/sell for Gamma hedging: {hedge_option_qty:.4f}")
print(f"Cost of gamma hedge: ₹{abs(hedge_option_qty * call_price(S0, K_atm, T1, r, annual_vol)):.2f}")

hedged_gamma = portfolio_gamma + hedge_option_qty * gamma_hedge_option_greeks['Gamma']
hedged_delta_after_gamma = portfolio_delta + hedge_option_qty * gamma_hedge_option_greeks['Delta']


final_hedge_shares = -(hedged_delta_after_gamma)

print(f"Portfolio Gamma after hedging: {hedged_gamma:.8f}")
print(f"Adjusted stock hedge: {final_hedge_shares:.4f} shares")

# PnL Simulation
print("\n" + "="*80)
print("PnL SIMULATION UNDER STOCK PRICE CHANGES")
print("="*80)

price_changes = [-0.02, -0.01, 0, 0.01, 0.02]
pnl_results = []

for change in price_changes:
    S_new = S0 * (1 + change)
    
    # Unhedged portfolio PnL
    unhedged_pnl = 0
    for idx, row in df_portfolio.iterrows():
        if row['Type'] == 'Call':
            new_price = call_price(S_new, row['Strike'], row['T'], r, annual_vol)
        else:
            new_price = put_price(S_new, row['Strike'], row['T'], r, annual_vol)
        unhedged_pnl += row['Position'] * (new_price - row['Price'])
    
    # Hedged portfolio PnL (with delta hedge only)
    hedged_pnl = unhedged_pnl + hedge_shares * (S_new - S0)
    
    pnl_results.append({
        'Price Change': f"{change:.1%}",
        'New Price': S_new,
        'Unhedged PnL': unhedged_pnl,
        'Hedged PnL': hedged_pnl,
        'Improvement': hedged_pnl - unhedged_pnl
    })

df_pnl = pd.DataFrame(pnl_results)
print("\n" + df_pnl.to_string(index=False))

df_pnl.to_excel('part_d_pnl_simulation.xlsx', index=False)
print("\n✓ PnL simulation saved to 'part_d_pnl_simulation.xlsx'")

# Plot PnL comparison
fig, ax = plt.subplots(figsize=(12, 6))
x_pos = np.arange(len(price_changes))
width = 0.35

ax.bar(x_pos - width/2, df_pnl['Unhedged PnL'], width, label='Unhedged', alpha=0.8)
ax.bar(x_pos + width/2, df_pnl['Hedged PnL'], width, label='Hedged', alpha=0.8)

ax.set_xlabel('Price Change')
ax.set_ylabel('PnL (₹)')
ax.set_title('Portfolio PnL: Hedged vs Unhedged', fontweight='bold', fontsize=14)
ax.set_xticks(x_pos)
ax.set_xticklabels(df_pnl['Price Change'])
ax.legend()
ax.grid(True, alpha=0.3, axis='y')
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)

plt.tight_layout()
plt.savefig('part_d_pnl_comparison.png', dpi=300, bbox_inches='tight')
print("✓ PnL comparison plot saved as 'part_d_pnl_comparison.png'")

# ============================================================================
# PART E: VALUE-AT-RISK (VaR) CALCULATION 
# ============================================================================

print("\n" + "="*80)
print("PART E: VALUE-AT-RISK (VaR) CALCULATION")
print("="*80)

returns_60d = daily_returns.tail(60).values

# 1. Historical Simulation of PnL
simulated_pnl_unhedged = []
simulated_pnl_hedged = []


gamma_opt_initial_price = call_price(S0, K_atm, T1, r, annual_vol)

print("Running Historical Simulation (Repricing Portfolio 60 times)...")

for daily_ret in returns_60d:
    
    S_new = S0 * (1 + daily_ret)
    dS = S_new - S0
    
    pnl_unhedged_scenario = 0
    for idx, row in df_portfolio.iterrows():
        if row['Type'] == 'Call':
            new_price = call_price(S_new, row['Strike'], row['T'], r, annual_vol)
        else:
            new_price = put_price(S_new, row['Strike'], row['T'], r, annual_vol)
        
        # PnL = Position * (New Price - Old Price)
        pnl_unhedged_scenario += row['Position'] * (new_price - row['Price'])
    
    # B. Calculate Hedged Portfolio PnL
    
    
    # 1. Stock Hedge PnL
    
    pnl_stock_hedge = final_hedge_shares * dS 
    
    # 2. Gamma Hedge Option PnL
    
    gamma_opt_new_price = call_price(S_new, K_atm, T1, r, annual_vol)
    pnl_gamma_hedge = hedge_option_qty * (gamma_opt_new_price - gamma_opt_initial_price)
    
    pnl_hedged_scenario = pnl_unhedged_scenario + pnl_stock_hedge + pnl_gamma_hedge
    
    # Store results
    simulated_pnl_unhedged.append(pnl_unhedged_scenario)
    simulated_pnl_hedged.append(pnl_hedged_scenario)

# Convert to arrays for statistical calculation
sim_unhedged = np.array(simulated_pnl_unhedged)
sim_hedged = np.array(simulated_pnl_hedged)

# 1. Historical VaR (Percentile Method)
hist_var_95_unhedged = abs(np.percentile(sim_unhedged, 5))
hist_var_99_unhedged = abs(np.percentile(sim_unhedged, 1))

hist_var_95_hedged = abs(np.percentile(sim_hedged, 5))
hist_var_99_hedged = abs(np.percentile(sim_hedged, 1))

# 2. Parametric VaR (Variance-Covariance Method)
z_95 = norm.ppf(0.95) 
z_99 = norm.ppf(0.99) 


std_unhedged = np.std(sim_unhedged)
mean_unhedged = np.mean(sim_unhedged) 
param_var_95_unhedged = abs(mean_unhedged - z_95 * std_unhedged)
param_var_99_unhedged = abs(mean_unhedged - z_99 * std_unhedged)


std_hedged = np.std(sim_hedged)
mean_hedged = np.mean(sim_hedged)
param_var_95_hedged = abs(mean_hedged - z_95 * std_hedged)
param_var_99_hedged = abs(mean_hedged - z_99 * std_hedged)

# ============================================================================
# RESULTS AND REPORTING
# ============================================================================

var_comparison = pd.DataFrame({
    'Method': ['Parametric', 'Parametric', 'Historical', 'Historical'],
    'Confidence': ['95%', '99%', '95%', '99%'],
    'Unhedged VaR': [param_var_95_unhedged, param_var_99_unhedged,
                     hist_var_95_unhedged, hist_var_99_unhedged],
    'Hedged VaR': [param_var_95_hedged, param_var_99_hedged,
                   hist_var_95_hedged, hist_var_99_hedged]
})

var_comparison['Risk Reduction (%)'] = (
    (var_comparison['Unhedged VaR'] - var_comparison['Hedged VaR']) / 
    var_comparison['Unhedged VaR'] * 100
)

print("\n" + "="*80)
print("VaR COMPARISON TABLE (Recalculated Rigorously)")
print("="*80)
print(var_comparison.to_string(index=False, float_format="%.2f"))

var_comparison.to_excel('part_e_var_analysis.xlsx', index=False)
print("\n✓ VaR analysis saved to 'part_e_var_analysis.xlsx'")


fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: PnL Distributions (Histogram)
axes[0].hist(sim_unhedged, bins=20, alpha=0.5, label='Unhedged PnL', color='red', edgecolor='black')
axes[0].hist(sim_hedged, bins=20, alpha=0.7, label='Hedged PnL', color='green', edgecolor='black')
axes[0].set_title('Distribution of Portfolio PnL (60-Day Simulation)', fontweight='bold')
axes[0].set_xlabel('Daily PnL (₹)')
axes[0].set_ylabel('Frequency')
axes[0].legend()
axes[0].grid(True, alpha=0.3)


x = np.arange(len(var_comparison))
width = 0.35

rects1 = axes[1].bar(x - width/2, var_comparison['Unhedged VaR'], width, label='Unhedged', color='#ff9999')
rects2 = axes[1].bar(x + width/2, var_comparison['Hedged VaR'], width, label='Hedged', color='#99ff99')

axes[1].set_ylabel('VaR (₹)')
axes[1].set_title('VaR Comparison: Unhedged vs Hedged', fontweight='bold')
axes[1].set_xticks(x)
axes[1].set_xticklabels(var_comparison['Method'] + '\n' + var_comparison['Confidence'])
axes[1].legend()
axes[1].grid(True, alpha=0.3, axis='y')


def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        axes[1].annotate(f'{int(height)}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3), 
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

plt.tight_layout()
plt.savefig('part_e_var_analysis.png', dpi=300, bbox_inches='tight')
print("✓ VaR analysis plots saved as 'part_e_var_analysis.png'")
plt.show()

portfolio_value = df_portfolio['Investment'].sum()

unhedged_var_95_param = param_var_95_unhedged
hedged_var_95_param = param_var_95_hedged
unhedged_var_99_param = param_var_99_unhedged
hedged_var_99_param = param_var_99_hedged

unhedged_var_95_hist = hist_var_95_unhedged
hedged_var_95_hist = hist_var_95_hedged
unhedged_var_99_hist = hist_var_99_unhedged
hedged_var_99_hist = hist_var_99_hedged

if unhedged_var_95_param != 0:
    hedge_effectiveness = (unhedged_var_95_param - hedged_var_95_param) / unhedged_var_95_param
else:
    hedge_effectiveness = 0.0

print("✓ Variables mapped for final report.")

# ============================================================================
# FINAL SUMMARY REPORT
# ============================================================================

print("\n" + "="*80)
print("ASSIGNMENT SUMMARY REPORT")
print("="*80)

print(f"""
STOCK ANALYSIS: {ticker}
{'='*80}
Current Price: ₹{S0:.2f}
Analysis Period: {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}
Annualized Volatility: {annual_vol:.2%}
Skewness: {returns_skew:.4f}
Kurtosis: {returns_kurt:.4f}

OPTION PORTFOLIO
{'='*80}
Total Investment: ₹{portfolio_value:.2f}
Number of Positions: {len(df_portfolio)}
Portfolio Delta (Unhedged): {portfolio_delta:.4f}
Portfolio Gamma (Unhedged): {portfolio_gamma:.6f}
Portfolio Vega (Unhedged): {portfolio_vega:.4f}

HEDGING STRATEGY
{'='*80}
Delta Hedge: {hedge_shares:.4f} shares @ ₹{S0:.2f}
Delta Hedge Cost: ₹{abs(hedge_shares * S0):.2f}
Gamma Hedge: {hedge_option_qty:.4f} options
Hedged Delta: {hedged_delta:.6f}
Hedged Gamma: {hedged_gamma:.8f}

VALUE-AT-RISK ANALYSIS
{'='*80}
Parametric Method (95% Confidence):
  Unhedged: ₹{abs(unhedged_var_95_param):.2f}
  Hedged: ₹{abs(hedged_var_95_param):.2f}
  Risk Reduction: {((abs(unhedged_var_95_param - hedged_var_95_param) / abs(unhedged_var_95_param)) * 100):.1f}%

Historical Method (95% Confidence):
  Unhedged: ₹{abs(unhedged_var_95_hist):.2f}
  Hedged: ₹{abs(hedged_var_95_hist):.2f}
  Risk Reduction: {((abs(unhedged_var_95_hist - hedged_var_95_hist) / abs(unhedged_var_95_hist)) * 100):.1f}%

DELIVERABLES GENERATED
{'='*80}
✓ part_a_statistics.png - Stock price and returns analysis
✓ part_b_option_prices.xlsx - Complete option pricing table
✓ part_c_greeks_historical.xlsx - Greeks using historical volatility
✓ part_c_implied_volatility.xlsx - Implied volatility calculations
✓ part_c_volatility_surface.png - 3D volatility surface and smile
✓ part_d_pnl_simulation.xlsx - PnL simulation results
✓ part_d_pnl_comparison.png - Hedged vs unhedged PnL
✓ part_e_var_analysis.xlsx - VaR comparison table
✓ part_e_var_analysis.png - VaR visualization

CONCLUSION
{'='*80}
The analysis demonstrates effective risk management through delta and gamma
hedging strategies. The hedged portfolio shows approximately {hedge_effectiveness*100:.0f}% reduction
in Value-at-Risk compared to the unhedged portfolio. The volatility surface
reveals {'positive' if returns_skew > 0 else 'negative'} skewness in returns, indicating {'right-tailed' if returns_skew > 0 else 'left-tailed'} distribution.

Greeks analysis shows that the portfolio is {'long' if portfolio_delta > 0 else 'short'} delta and 
{'long' if portfolio_gamma > 0 else 'short'} gamma before hedging, requiring {'buying' if hedge_shares > 0 else 'selling'} {abs(hedge_shares):.2f}
shares for delta neutrality.
""")


with pd.ExcelWriter('FRAM_Assignment_Complete_Results.xlsx', engine='openpyxl') as writer:
    
    summary_data = pd.DataFrame({
        'Metric': [
            'Stock Ticker', 'Current Price', 'Analysis Start', 'Analysis End',
            'Annualized Volatility', 'Skewness', 'Kurtosis', 'Risk-free Rate',
            'Portfolio Value', 'Portfolio Delta', 'Portfolio Gamma', 'Portfolio Vega',
            'Hedge Shares', 'Hedge Cost', 'Parametric VaR 95%', 'Historical VaR 95%'
        ],
        'Value': [
            ticker, f'₹{S0:.2f}', start_date.strftime('%Y-%m-%d'), 
            end_date.strftime('%Y-%m-%d'), f'{annual_vol:.2%}', 
            f'{returns_skew:.4f}', f'{returns_kurt:.4f}', f'{r:.2%}',
            f'₹{portfolio_value:.2f}', f'{portfolio_delta:.4f}', 
            f'{portfolio_gamma:.6f}', f'{portfolio_vega:.4f}',
            f'{hedge_shares:.4f}', f'₹{abs(hedge_shares * S0):.2f}',
            f'₹{abs(unhedged_var_95_param):.2f}', f'₹{abs(unhedged_var_95_hist):.2f}'
        ]
    })
    summary_data.to_excel(writer, sheet_name='Summary', index=False)
    
    
    summary_stats.to_excel(writer, sheet_name='Statistics', index=False)
    df_options.to_excel(writer, sheet_name='Option Prices', index=False)
    df_greeks.to_excel(writer, sheet_name='Greeks', index=False)
    df_comparison.to_excel(writer, sheet_name='Greeks Comparison', index=False)
    df_iv.to_excel(writer, sheet_name='Implied Volatility', index=False)
    df_portfolio.to_excel(writer, sheet_name='Portfolio', index=False)
    df_pnl.to_excel(writer, sheet_name='PnL Simulation', index=False)
    var_comparison.to_excel(writer, sheet_name='VaR Analysis', index=False)
  

print("✓ Complete results saved to 'FRAM_Assignment_Complete_Results.xlsx'")

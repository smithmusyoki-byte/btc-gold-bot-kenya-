import time
import numpy as np
from datetime import datetime, timedelta
import ccxt # The library used to communicate with Kraken

# --- GLOBAL CONFIGURATION (MANDATORY) ---
EXCHANGE_ID = 'kraken'
# Kraken uses XBT for Bitcoin and PAXG (Paxos Gold) for the gold pair
PAIR_BTC = 'XBT/USD'  
PAIR_GOLD = 'PAXG/USD' 
# TIME_FRAME is the candle period used for analysis
TIME_FRAME = '1h' 
# ----------------------------------------

class BtcGoldSpreadBot:
    """
    Live trading bot framework using CCXT to connect to Kraken.
    It implements a strict 1:3 Risk-Reward mean-reversion spread strategy 
    with a modified, slightly shorter lookback window.
    """

    def __init__(self, api_key, secret_key):
        # 1. Initialize CCXT and Exchange
        try:
            self.exchange = ccxt.kraken({
                'apiKey': api_key,
                'secret': secret_key,
                'timeout': 30000,
                'enableRateLimit': True,
            })
            print(f"Successfully initialized connection to {EXCHANGE_ID.upper()}.")
        except Exception as e:
            print(f"ERROR: Could not connect to CCXT/Kraken. Details: {e}")
            self.exchange = None
            return

        # 2. Strategy Parameters (New Parameters)
        self.lookback_window = 75     # Shorter memory/lookback period
        self.z_score_threshold = 2.2  # Slightly higher Z-score required for entry (more selective)
        self.risk_factor = 0.6        # Stop-Loss distance (1R is 0.6 * StdDev)
        self.min_rr_ratio = 3.0       # Minimum Reward-to-Risk ratio (1:3)
        
        # 3. State and Trade Sizing (Different fixed sizes)
        self.recent_spreads = []      
        self.position = 'FLAT'        
        self.btc_size = 0.002         # New fixed size for BTC side (larger than before)
        self.gold_size = 0.02         # New fixed size for PAXG side
        
    def get_market_data(self):
        """
        Fetches real-time OHLCV data using the CCXT library for both pairs.
        """
        if not self.exchange:
            return None, None
        
        try:
            # Fetch historical candles for the defined lookback window
            btc_ohlcv = self.exchange.fetch_ohlcv(PAIR_BTC, TIME_FRAME, limit=self.lookback_window)
            gold_ohlcv = self.exchange.fetch_ohlcv(PAIR_GOLD, TIME_FRAME, limit=self.lookback_window)
            
            if not btc_ohlcv or not gold_ohlcv or len(btc_ohlcv) < self.lookback_window or len(gold_ohlcv) < self.lookback_window:
                print("--- WARNING: Not enough data points fetched. Market may be restricted. ---")
                return None, None
            
            # Extract 'Close' prices (index 4) and calculate the spread for all historical points
            btc_prices = [candle[4] for candle in btc_ohlcv]
            gold_prices = [candle[4] for candle in gold_ohlcv]
            
            self.recent_spreads = [np.log(b) - np.log(g) for b, g in zip(btc_prices, gold_prices)]
            
            # Return the latest price for the final calculation
            return btc_prices[-1], gold_prices[-1]
            
        except ccxt.ExchangeError as e:
            print(f"--- CCXT ERROR (Data Fetch): {e} ---")
            return None, None
        except Exception as e:
            print(f"--- GENERAL ERROR (Data Fetch): {e} ---")
            return None, None

    def calculate_spread_signal(self, btc_price, gold_price):
        """Calculates the Z-score and determines the trading signal."""
        current_spread = np.log(btc_price) - np.log(gold_price)
        
        mean_spread = np.mean(self.recent_spreads)
        std_dev_spread = np.std(self.recent_spreads)
        
        if std_dev_spread == 0:
            return 0.0, "HOLD", mean_spread, std_dev_spread
        
        z_score = (current_spread - mean_spread) / std_dev_spread
        
        signal = "HOLD"
        if z_score > self.z_score_threshold:
            # Spread is high -> expected to revert down
            signal = "SHORT_SPREAD" 
        elif z_score < -self.z_score_threshold:
            # Spread is low -> expected to revert up
            signal = "LONG_SPREAD"
            
        return z_score, signal, mean_spread, std_dev_spread

    def execute_trade(self, signal, current_spread, mean_spread, std_dev_spread):
        """
        Executes real (paper) orders only if the 1:3 RR rule passes,
        and manages existing position exits.
        """
        if not self.exchange:
            print("Cannot execute trade: Exchange connection failed.")
            return

        # --- PART A: EXIT LOGIC (Check if we need to close) ---
        if self.position != 'FLAT':
            # Exit target: When the spread reverts halfway back to the mean (0.5 SD)
            reversion_distance = 0.5 * std_dev_spread
            
            if self.position == 'LONG' and current_spread >= mean_spread - reversion_distance:
                self._close_position('LONG')
                self.position = 'FLAT'
                
            elif self.position == 'SHORT' and current_spread <= mean_spread + reversion_distance:
                self._close_position('SHORT')
                self.position = 'FLAT'
            
            return

        # --- PART B: ENTRY LOGIC & 1:3 RR CHECK ---

        if signal == "HOLD":
            return

        risk_R = self.risk_factor * std_dev_spread
        required_reward = self.min_rr_ratio * risk_R
        potential_profit_distance = abs(current_spread - mean_spread)

        # 1:3 RR Check
        if potential_profit_distance < required_reward:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] NO TRADE: RR < 1:3. Potential: {potential_profit_distance:+.3f} | Min Required (3R): {required_reward:+.3f}")
            return

        # If RR check passes, open the position
        try:
            if signal == "LONG_SPREAD":
                print(f"[{datetime.now().strftime('%H:%M:%S')}] *** ENTRY: LONG SPREAD (1:3 RR PASS) ***")
                # Leg 1: Buy BTC, Leg 2: Sell Gold
                self._place_order(PAIR_BTC, 'buy', self.btc_size)
                self._place_order(PAIR_GOLD, 'sell', self.gold_size)
                self.position = 'LONG'
                
            elif signal == "SHORT_SPREAD":
                print(f"[{datetime.now().strftime('%H:%M:%S')}] *** ENTRY: SHORT SPREAD (1:3 RR PASS) ***")
                # Leg 1: Sell BTC, Leg 2: Buy Gold
                self._place_order(PAIR_BTC, 'sell', self.btc_size)
                self._place_order(PAIR_GOLD, 'buy', self.gold_size)
                self.position = 'SHORT'
                
            print(f"   Position Status: {self.position}. Size: {self.btc_size} {PAIR_BTC} and {self.gold_size} {PAIR_GOLD}")

        except ccxt.ExchangeError as e:
            print(f"!!! CRITICAL ORDER ERROR: {e}")
            self.position = 'FLAT' 

    def _place_order(self, symbol, side, amount):
        """Helper to place a market order."""
        # Note: In a real scenario, you would use 'limit' orders for better execution
        order = self.exchange.create_order(symbol, 'market', side, amount)
        print(f"   {symbol} {side.upper()} order placed: {order['id']}")
        return order

    def _close_position(self, side):
        """Helper to close the two legs of the spread."""
        print(f"Closing {side} position...")
        try:
            if side == 'LONG':
                # Close LONG (Buy BTC, Sell Gold) -> Close order: Sell BTC, Buy Gold
                self._place_order(PAIR_BTC, 'sell', self.btc_size)
                self._place_order(PAIR_GOLD, 'buy', self.gold_size)
            elif side == 'SHORT':
                # Close SHORT (Sell BTC, Buy Gold) -> Close order: Buy BTC, Sell Gold
                self._place_order(PAIR_BTC, 'buy', self.btc_size)
                self._place_order(PAIR_GOLD, 'sell', self.gold_size)
            print("Position successfully closed.")
        except Exception as e:
            print(f"Error closing position: {e}")
            
    def run_bot(self):
        """
        The main loop. This will execute ONE cycle per scheduled task on PythonAnywhere.
        """
        print(f"\n--- BOT CHECK STARTED: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
        
        btc_price, gold_price = self.get_market_data()
        
        if btc_price is None or gold_price is None or not self.recent_spreads:
            print("--- MARKET DATA UNAVAILABLE or insufficient history. BOT SHUTTING DOWN. ---")
            return
        
        # Calculate signal
        z_score, signal, mean_spread, std_dev_spread = self.calculate_spread_signal(btc_price, gold_price)
        
        print(f" Current Spread: {self.recent_spreads[-1]:+.3f} | Mean: {mean_spread:+.3f} | Z-Score: {z_score:+.2f}")
        print(f" Signal: {signal} | Current Position: {self.position}")
        
        # Execute checks and trades
        self.execute_trade(signal, self.recent_spreads[-1], mean_spread, std_dev_spread)
        
        print(f"--- BOT CHECK FINISHED. ---")


# --- Execution ---
if __name__ == "__main__":
    # >>>>>>>>>>>>>> YOUR KRAKEN API KEYS GO HERE <<<<<<<<<<<<<<
    # These must be your keys with Query and Trade permissions.
    API_KEY = "j5iniSDSy1GdBAz1/V6kI7jwvgKPEiAR87BvoJ42UnyNX3O6m1lNclq" 
    SECRET_KEY = "kOMPIQbESN64KW/GxTmtc9bS+hYftIMCrU0GmXYQDr2FyUnRSfPISOgg1N15/C6aihWyinwRMfe1LVqfm/S3MA==" 

    bot = BtcGoldSpreadBot(API_KEY, SECRET_KEY)
    
    # Run the bot once (the scheduled task will repeat this)
    bot.run_bot()


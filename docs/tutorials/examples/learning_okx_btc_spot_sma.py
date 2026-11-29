"""Learning OKX BTC Spot SMA
A long-only hourly exercise with an explicit venue and a fixed target weight.
"""

# @param period int 20 range=5:60:5
# @param target_pct float 0.30 range=0.05:0.50:0.05


def initialize(context):
    g.exchange_id = "okx"
    g.symbol = "Crypto:BTC/USDT@okx:spot"
    context.set_universe([g.symbol])
    context.subscribe(frequency="1h")
    context.set_benchmark(g.symbol)
    context.set_metadata(direction_mode="long_only")
    context.set_warmup(120)


def handle_data(context, data):
    period = int(context.params.get("period", 20))
    target_pct = float(context.params.get("target_pct", 0.30))
    bars = get_history(period + 1, "1h", "close", g.symbol)
    if len(bars) < period:
        return

    price = float(bars["close"].iloc[-1])
    average = float(bars["close"].tail(period).mean())
    position = get_position(g.symbol)

    if price > average and position.amount <= 0:
        order_target_percent(
            g.symbol,
            target_pct,
            reason="learning_sma_entry",
            stop_loss_pct=0.05,
        )
    elif price <= average and position.amount > 0:
        order_target_percent(
            g.symbol,
            0.0,
            reason="learning_sma_exit",
        )

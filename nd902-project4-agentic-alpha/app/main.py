import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from storage.csv_storage import CSVStorage
from data.market_data import MarketData
from agents.pydantic_agents import PydanticTradingAgentSystem, Dependencies

# Initialize components
storage = CSVStorage()
market_data = MarketData()


# Initialize PydanticAI system
@st.cache_resource
def get_pydantic_agents():
    return PydanticTradingAgentSystem(use_openai=True)

def extract_readable_text(analysis_obj, field_name, field_name2):
    if hasattr(analysis_obj, field_name):
        return getattr(analysis_obj, field_name)
    elif hasattr(analysis_obj, field_name2):
        return getattr(analysis_obj, field_name2)
    else:
        return str(analysis_obj)
            
def resolve_symbol(symbol=None):
    """Single source of truth for the ticker: the symbol chosen in the UI (st.session_state.symbol)."""
    return (symbol or st.session_state.get("symbol") or "AAPL").strip().upper()


# Individual Agent Functions
def run_market_analyst(symbol=None):
    """Run Market Analyst Agent individually (symbol defaults to st.session_state.symbol)"""
    try:
        symbol = resolve_symbol(symbol)
        pydantic_system = get_pydantic_agents()
        print(f"📈 Running Market Analyst for {symbol}...")
        
        # The Strategy and Risk agents run on their own (see run_strategy_agent / run_risk_manager),
        # so the Market Analyst only runs the market analysis here.
        market_results = pydantic_system.run_market_analysis(symbol, st.session_state.data,
                                                             include_strategy_and_risk=False)
        
        if "error" in market_results:
            return {"error": market_results["error"]}
        
        market_analysis = market_results.get("market_analysis", {}).get("analysis", "No market analysis available")
        
        market_text = extract_readable_text(market_analysis, "market_analysis", "analysis")
        
        return {
            "analysis": market_text,
            "confidence": 0.8,
            "raw_results": market_results,
            "timestamp": pd.Timestamp.now()
        }
    except Exception as e:
        return {"error": str(e)}

def run_strategy_agent(symbol=None):
    """Run Strategy Agent individually (independent of the Market Analyst run)"""
    if st.session_state.get("data") is None:
        return {"error": "❌ Please load stock data first - Strategy Agent needs market data"}
    
    try:
        symbol = resolve_symbol(symbol)
        pydantic_system = get_pydantic_agents()
        print(f"🎯 Running Strategy Agent for {symbol}...")
        
        strategy_results = pydantic_system.run_strategy_analysis(symbol, st.session_state.data)
        if "error" in strategy_results:
            return {"error": strategy_results["error"]}
        
        strategy_analysis = strategy_results.get("strategy_analysis", {}).get("analysis", "No strategy analysis available")
        strategy_text = extract_readable_text(strategy_analysis, "rationale", "rationale")
        confidence = getattr(strategy_analysis, "confidence", 0.75)
        signal = getattr(getattr(strategy_analysis, "decision", None), "value", None)
        
        return {
            "analysis": strategy_text,
            "signal": signal,
            "confidence": confidence,
            "raw_analysis": strategy_analysis,
            "timestamp": pd.Timestamp.now()
        }
    except Exception as e:
        return {"error": str(e)}

def run_risk_manager(symbol=None):
    """Run Risk Manager Agent individually (independent of the Market Analyst run)"""
    if st.session_state.get("data") is None:
        return {"error": "❌ Please load stock data first - Risk Manager needs market data"}
    
    try:
        symbol = resolve_symbol(symbol)
        pydantic_system = get_pydantic_agents()
        print(f"⚠️ Running Risk Manager for {symbol}...")
        
        risk_results = pydantic_system.run_risk_analysis(symbol, st.session_state.data)
        if "error" in risk_results:
            return {"error": risk_results["error"]}
        
        risk_analysis = risk_results.get("risk_analysis", {}).get("analysis", "No risk analysis available")
        risk_text = extract_readable_text(risk_analysis, "rationale", "rationale")
        confidence = getattr(risk_analysis, "confidence", 0.85)
        risk_level = getattr(getattr(risk_analysis, "risk_level", None), "value", None)
        
        return {
            "analysis": risk_text,
            "risk_level": risk_level,
            "confidence": confidence,
            "raw_analysis": risk_analysis,
            "timestamp": pd.Timestamp.now()
        }
    except Exception as e:
        return {"error": str(e)}

def run_regulatory_agent(symbol=None):
    """Run Regulatory Agent individually (Reg M compliance check + audit entry)"""
    symbol = resolve_symbol(symbol)
    # Check if other agents have run
    missing_agents = []
    if 'market_analysis' not in st.session_state or not st.session_state.market_analysis:
        missing_agents.append("Market Analyst")
    if 'strategy_analysis' not in st.session_state or not st.session_state.strategy_analysis:
        missing_agents.append("Strategy Agent")
    
    if missing_agents:
        return {"error": f"❌ Please run {', '.join(missing_agents)} first - Regulatory Agent needs their analysis"}
    
    try:
        pydantic_system = get_pydantic_agents()
        print(f"🏛️ Running Regulatory Agent for {symbol}...")
        
        # Give the Regulatory Agent the market + strategy signals gathered so far
        trading_signals = {
            "market_analysis": st.session_state.market_analysis.get("analysis"),
            "strategy_analysis": st.session_state.strategy_analysis.get("analysis"),
            "strategy_signal": st.session_state.strategy_analysis.get("signal"),
        }
        regulatory_results = pydantic_system.run_regulatory_compliance(symbol, trading_signals, data=st.session_state.data)
        if "error" in regulatory_results:
            return {"error": regulatory_results["error"]}
        
        compliance_data = regulatory_results.get("analysis", "No regulatory analysis")
        if hasattr(compliance_data, 'explanation'):
            compliance_text = compliance_data.explanation
            status = compliance_data.compliance_status.value if hasattr(compliance_data.compliance_status, 'value') else str(compliance_data.compliance_status)
            recommendation = compliance_data.recommendation
        else:
            compliance_text = str(compliance_data)
            status = "PROCESSED_BY_PYDANTICAI"
            recommendation = "SEE_AGENT_OUTPUT"
        
        result = {
            "analysis": compliance_text,
            "compliance_status": status,
            "recommendation": recommendation,
            "violations": list(getattr(compliance_data, "violations", []) or []),
            "confidence": getattr(compliance_data, "confidence", 0.9),
            "raw_analysis": compliance_data,
            "timestamp": pd.Timestamp.now()
        }
        
        # Save audit entry for regulatory compliance
        storage.save_audit_entry(
            symbol=symbol,
            decision_type="REGULATORY",
            action=recommendation,
            confidence=result["confidence"],
            rationale=compliance_text,
            compliance_status=status
        )
        
        return result
    except Exception as e:
        return {"error": str(e)}

def run_supervisor_agent(symbol=None):
    """Run Supervisor Agent individually"""
    symbol = resolve_symbol(symbol)
    # Check if ALL other agents have run
    missing_agents = []
    if 'market_analysis' not in st.session_state or not st.session_state.market_analysis:
        missing_agents.append("Market Analyst")
    if 'strategy_analysis' not in st.session_state or not st.session_state.strategy_analysis:
        missing_agents.append("Strategy Agent")
    if 'risk_analysis' not in st.session_state or not st.session_state.risk_analysis:
        missing_agents.append("Risk Manager")
    if 'regulatory_analysis' not in st.session_state or not st.session_state.regulatory_analysis:
        missing_agents.append("Regulatory Agent")
    
    if missing_agents:
        return {"error": f"❌ Please run {', '.join(missing_agents)} first - Supervisor needs ALL agent analysis"}
    
    try:
        pydantic_system = get_pydantic_agents()
        print(f"🎯 Running Supervisor Agent for {symbol}...")
        
        # Collect what every agent produced (kept in session state) for the Supervisor
        all_analysis = {
            "market_analysis": {"agent": "market_analyst",
                                "analysis": st.session_state.market_analysis["raw_results"].get("market_analysis", {}).get("analysis", st.session_state.market_analysis["analysis"])},
            "strategy_analysis": {"agent": "strategy_agent",
                                  "analysis": st.session_state.strategy_analysis.get("raw_analysis", st.session_state.strategy_analysis["analysis"])},
            "risk_analysis": {"agent": "risk_manager",
                              "analysis": st.session_state.risk_analysis.get("raw_analysis", st.session_state.risk_analysis["analysis"])},
            "regulatory_analysis": {"agent": "regulatory_agent",
                                    "analysis": st.session_state.regulatory_analysis.get("raw_analysis", st.session_state.regulatory_analysis["analysis"])},
        }
        supervisor_results = pydantic_system.run_supervisor_decision(symbol, all_analysis)
        if "error" in supervisor_results:
            return {"error": supervisor_results["error"]}
        
        supervisor_data = supervisor_results.get("decision", "No supervisor decision available")
        if hasattr(supervisor_data, 'rationale'):
            decision_signal = supervisor_data.final_decision.value if hasattr(supervisor_data.final_decision, 'value') else str(supervisor_data.final_decision)
            decision_text = f"FINAL DECISION: {decision_signal}\n\nANALYSIS: {supervisor_data.rationale}"
            confidence = supervisor_data.confidence
        else:
            decision_text = str(supervisor_data)
            confidence = supervisor_results.get("confidence", 0.8)
            decision_signal = "HOLD"
        
        result = {
            "analysis": decision_text,
            "decision": decision_signal,
            "confidence": confidence,
            "timestamp": pd.Timestamp.now()
        }
        
        # Save audit entry for supervisor decision
        storage.save_audit_entry(
            symbol=symbol,
            decision_type="SUPERVISOR", 
            action=decision_signal,
            confidence=confidence,
            rationale=decision_text
        )
        
        return result
    except Exception as e:
        return {"error": str(e)}

def run_trading_signal_agent(symbol=None):
    """Run the Trading Signal Agent (typed PydanticAI agent returning a validated TradingDecision)"""
    if st.session_state.get("data") is None:
        return {"error": "❌ Please load stock data first - Trading Signal Agent needs market data"}
    
    try:
        symbol = resolve_symbol(symbol)
        pydantic_system = get_pydantic_agents()
        print(f"🚦 Running Trading Signal Agent for {symbol}...")
        
        signal_results = pydantic_system.run_trading_signal_analysis(symbol, st.session_state.data)
        if "error" in signal_results:
            return {"error": signal_results["error"]}
        
        decision = signal_results["analysis"]  # validated TradingDecision
        result = {
            "analysis": decision.rationale,
            "signal": decision.decision.value,          # BUY / SELL / HOLD
            "risk_level": decision.risk_level.value,    # LOW / MEDIUM / HIGH
            "confidence": decision.confidence,
            "position_size_percent": decision.position_size_percent,
            "entry_price": decision.entry_price,
            "exit_price": decision.exit_price,
            "raw_analysis": decision,
            "timestamp": pd.Timestamp.now()
        }
        
        # Keep an auditable record of the signal
        storage.save_audit_entry(
            symbol=symbol,
            decision_type="TRADING_SIGNAL",
            action=result["signal"],
            confidence=decision.confidence,
            rationale=decision.rationale,
            risk_level=result["risk_level"],
            position_size=str(decision.position_size_percent) if decision.position_size_percent is not None else None
        )
        
        return result
    except Exception as e:
        return {"error": str(e)}

def save_trade_to_database(symbol):
    """Save all agent results to CSV database when Trade button is clicked"""
    try:
        # Check if supervisor has run (which means all agents should have run)
        if 'supervisor_analysis' not in st.session_state or not st.session_state.supervisor_analysis:
            return "❌ Please run all agents first, especially Supervisor Agent, before executing trade"
        
        # Save each agent's decision to CSV
        if 'market_analysis' in st.session_state and st.session_state.market_analysis:
            storage.save_trading_decision(symbol, "Market Analysis Completed", 
                                        st.session_state.market_analysis['confidence'], 'market_analyst')
        
        if 'strategy_analysis' in st.session_state and st.session_state.strategy_analysis:
            storage.save_trading_decision(symbol, "Strategy Analysis Completed", 
                                        st.session_state.strategy_analysis['confidence'], 'strategy_agent')
        
        if 'risk_analysis' in st.session_state and st.session_state.risk_analysis:
            storage.save_trading_decision(symbol, "Risk Analysis Completed", 
                                        st.session_state.risk_analysis['confidence'], 'risk_manager')
        
        if 'regulatory_analysis' in st.session_state and st.session_state.regulatory_analysis:
            storage.save_trading_decision(symbol, st.session_state.regulatory_analysis['recommendation'], 
                                        st.session_state.regulatory_analysis['confidence'], 'regulatory_agent')
        
        if 'supervisor_analysis' in st.session_state and st.session_state.supervisor_analysis:
            storage.save_trading_decision(symbol, st.session_state.supervisor_analysis['decision'], 
                                        st.session_state.supervisor_analysis['confidence'], 'supervisor')
        
        return f"✅ Trade executed and saved to database for {symbol} at {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}"
        
    except Exception as e:
        return f"❌ Error saving trade: {str(e)}"



# Streamlit UI for AI Agent Teaching
st.set_page_config(page_title="AI Agent Hedgefund", layout="wide")

# Initialize session state
if 'signals' not in st.session_state:
    st.session_state.signals = None
if 'trend_analysis' not in st.session_state:
    st.session_state.trend_analysis = None
if 'sentiment_analysis' not in st.session_state:
    st.session_state.sentiment_analysis = None
if 'regulatory_analysis' not in st.session_state:
    st.session_state.regulatory_analysis = None
if 'decision' not in st.session_state:
    st.session_state.decision = None
if 'symbol' not in st.session_state:
    st.session_state.symbol = "AAPL"
if 'data' not in st.session_state:
    st.session_state.data = None
if 'chart_ready' not in st.session_state:
    st.session_state.chart_ready = False
for _key in ('market_analysis', 'strategy_analysis', 'risk_analysis',
             'supervisor_analysis', 'trading_signal_analysis'):
    if _key not in st.session_state:
        st.session_state[_key] = None

# Main dashboard - single focused view
st.title("🤖 AI Agent Interaction Teaching Dashboard")

# Educational content about AI agents
st.markdown("""
This dashboard demonstrates how **PydanticAI** (the type-safe Python agent framework) enables AI agents to collaborate:
- **Market Analyst Agent**: Uses advanced tools to fetch stock data, calculate Fibonacci levels, and analyze sentiment
- **Strategy Agent**: Develops trading strategies using technical indicators and generates buy/sell signals
- **Regulatory Agent**: Ensures SEC Regulation M compliance and maintains detailed audit trails
- **Risk Manager Agent**: Assesses portfolio risk, volatility patterns, and position sizing
- **Supervisor Agent**: Makes final decisions by analyzing all agent inputs and managing portfolio exposure
- **Trading Signal Agent**: A typed PydanticAI agent that returns a validated `TradingDecision` (BUY/SELL/HOLD signal + LOW/MEDIUM/HIGH risk level)

""")

# Sidebar for symbol selection and controls
st.sidebar.markdown("### 📊 Stock Selection")

# Add popular symbols for easy selection
popular_symbols = market_data.get_popular_symbols()
selected_from_list = st.sidebar.selectbox("Choose a popular stock:",
                                          options=[''] + popular_symbols,
                                          format_func=lambda x: f"{x}"
                                          if x else "Select a symbol...")

# Manual input
new_symbol = st.sidebar.text_input("Or enter any symbol:",
                                   value=st.session_state.symbol)

# Use selected symbol if one was chosen from dropdown
if selected_from_list:
    new_symbol = selected_from_list

# Check if symbol changed
new_symbol = (new_symbol or "").strip().upper() or st.session_state.symbol
if new_symbol != st.session_state.symbol:
    st.session_state.symbol = new_symbol
    st.session_state.chart_ready = False
    st.session_state.data = None
    st.session_state.signals = None
    st.session_state.trend_analysis = None
    st.session_state.sentiment_analysis = None
    st.session_state.decision = None
    # Results belong to one symbol: clear every agent result so no agent sees a stale symbol
    for _key in ('market_analysis', 'strategy_analysis', 'risk_analysis', 'regulatory_analysis',
                 'supervisor_analysis', 'trading_signal_analysis'):
        st.session_state[_key] = None

load_data_button = st.sidebar.button("Load Stock Data")
# Individual Agent Buttons - Replace old analyze button
st.sidebar.write("**🤖 Run Individual AI Agents:**")

market_button = st.sidebar.button("📈 Market Analyst", use_container_width=True, key="market_btn")
strategy_button = st.sidebar.button("🎯 Strategy Agent", use_container_width=True, key="strategy_btn") 
risk_button = st.sidebar.button("⚠️ Risk Manager", use_container_width=True, key="risk_btn")
regulatory_button = st.sidebar.button("🏛️ Regulatory Agent", use_container_width=True, key="regulatory_btn")
supervisor_button = st.sidebar.button("🎯 Supervisor Agent", use_container_width=True, key="supervisor_btn")
signal_button = st.sidebar.button("🚦 Trading Signal Agent", use_container_width=True, key="signal_btn")

st.sidebar.write("---")
st.sidebar.write("**💰 Execute Trade:**")
trade_button = st.sidebar.button("🚀 EXECUTE TRADE", type="primary", use_container_width=True, key="trade_btn")


# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📈 Price Chart with Technical Indicators")

    if load_data_button or st.session_state.chart_ready:
        with st.spinner(f"Loading data for {st.session_state.symbol}..."):
            if load_data_button or st.session_state.data is None:
                data = market_data.get_stock_data(st.session_state.symbol)
                if not data.empty:
                    data = market_data.calculate_technical_indicators(data)
                    st.session_state.data = data
                    st.session_state.chart_ready = True
                else:
                    st.error(
                        f"No data available for {st.session_state.symbol}. Please try another symbol."
                    )
                    fig = go.Figure()
                    st.plotly_chart(fig, use_container_width=True)
                    st.session_state.chart_ready = False
            else:
                data = st.session_state.data

        if st.session_state.chart_ready and not data.empty:
            fig = go.Figure()

            # Candlestick chart
            fig.add_trace(
                go.Candlestick(x=data.index,
                               open=data['Open'],
                               high=data['High'],
                               low=data['Low'],
                               close=data['Close'],
                               name='OHLC'))

            # Bollinger Bands if available
            if 'Upper_Band' in data.columns and 'Lower_Band' in data.columns and pd.notna(
                    data['Upper_Band'].iloc[-1]):
                fig.add_trace(
                    go.Scatter(x=data.index,
                               y=data['Upper_Band'],
                               name='Upper Band',
                               line=dict(color='gray', dash='dash')))

                fig.add_trace(
                    go.Scatter(x=data.index,
                               y=data['Lower_Band'],
                               name='Lower Band',
                               line=dict(color='gray', dash='dash'),
                               fill='tonexty'))

            fig.update_layout(title=f"{st.session_state.symbol} Stock Price")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info(
            f"Click 'Load Stock Data' to view the price chart for {st.session_state.symbol}"
        )

# Handle Individual Agent Button Clicks
if 'data' in st.session_state and st.session_state.data is not None and not st.session_state.data.empty:
    symbol = st.session_state.symbol
    
    # Market Analyst Button
    if market_button:
        with st.spinner("📈 Running Market Analyst..."):
            result = run_market_analyst()
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.market_analysis = result
                st.success("✅ Market Analyst completed!")
                st.rerun()
    
    # Strategy Agent Button
    if strategy_button:
        with st.spinner("🎯 Running Strategy Agent..."):
            # symbol comes from st.session_state.symbol (set by the sidebar)
            result = run_strategy_agent()
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.strategy_analysis = result
                st.success("✅ Strategy Agent completed!")
                st.rerun()
    
    # Risk Manager Button
    if risk_button:
        with st.spinner("⚠️ Running Risk Manager..."):
            # symbol comes from st.session_state.symbol (set by the sidebar)
            result = run_risk_manager()
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.risk_analysis = result
                st.success("✅ Risk Manager completed!")
                st.rerun()
    
    # Regulatory Agent Button
    if regulatory_button:
        with st.spinner("🏛️ Running Regulatory Agent..."):
            result = run_regulatory_agent(symbol)
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.regulatory_analysis = result
                st.success("✅ Regulatory Agent completed!")
                st.rerun()
    
    # Supervisor Agent Button
    if supervisor_button:
        with st.spinner("🎯 Running Supervisor Agent..."):
            result = run_supervisor_agent(symbol)
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.supervisor_analysis = result
                st.success("✅ Supervisor Agent completed!")
                st.rerun()
    
    # Trading Signal Agent Button
    if signal_button:
        with st.spinner("🚦 Running Trading Signal Agent..."):
            result = run_trading_signal_agent()
            if "error" in result:
                st.error(result["error"])
            else:
                st.session_state.trading_signal_analysis = result
                st.success("✅ Trading Signal Agent completed!")
                st.rerun()
    
    # Trade Button
    if trade_button:
        with st.spinner("💰 Executing trade and saving to database..."):
            trade_result = save_trade_to_database(symbol)
            if "❌" in trade_result:
                st.error(trade_result)
            else:
                st.success(trade_result)
                st.rerun()
else:
    if market_button or strategy_button or risk_button or regulatory_button or supervisor_button or signal_button or trade_button:
        st.error("Please load stock data first by clicking 'Load Stock Data'.")

with col2:
    st.subheader("🤖 Individual AI Agent Results")
    
    # Show execution progress
    agents_run = 0
    total_agents = 5
    
    if 'market_analysis' in st.session_state and st.session_state.market_analysis:
        agents_run += 1
    if 'strategy_analysis' in st.session_state and st.session_state.strategy_analysis:
        agents_run += 1
    if 'risk_analysis' in st.session_state and st.session_state.risk_analysis:
        agents_run += 1
    if 'regulatory_analysis' in st.session_state and st.session_state.regulatory_analysis:
        agents_run += 1
    if 'supervisor_analysis' in st.session_state and st.session_state.supervisor_analysis:
        agents_run += 1
    
    progress = agents_run / total_agents
    st.write(f"**Analysis Progress: {agents_run}/{total_agents} agents completed**")
    st.progress(progress)
    
    if agents_run == total_agents:
        st.success("🎉 All agents completed! Click Execute Trade to save results to database.")
    elif agents_run > 0:
        st.info(f"📊 {agents_run} agents completed. Continue running remaining agents.")

    # Market Analyst Results
    if 'market_analysis' in st.session_state and st.session_state.market_analysis:
        with st.expander("📈 Market Analyst Results", expanded=False):
            result = st.session_state.market_analysis
            st.write(result['analysis'])
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("📈 Market Analyst: Not run yet - Click button in sidebar")
    
    # Strategy Agent Results
    if 'strategy_analysis' in st.session_state and st.session_state.strategy_analysis:
        with st.expander("🎯 Strategy Agent Results", expanded=False):
            result = st.session_state.strategy_analysis
            st.write(result['analysis'])
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("🎯 Strategy Agent: Not run yet (load stock data first)")
    
    # Risk Manager Results
    if 'risk_analysis' in st.session_state and st.session_state.risk_analysis:
        with st.expander("⚠️ Risk Manager Results", expanded=False):
            result = st.session_state.risk_analysis
            st.write(result['analysis'])
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("⚠️ Risk Manager: Not run yet (load stock data first)")
    
    # Trading Signal Agent Results (validated TradingDecision)
    if st.session_state.get('trading_signal_analysis'):
        with st.expander("🚦 Trading Signal Agent Results", expanded=True):
            result = st.session_state.trading_signal_analysis
            st.write(f"**Signal:** {result['signal']}")
            st.write(f"**Risk Level:** {result['risk_level']}")
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            if result.get('position_size_percent') is not None:
                st.write(f"**Position Size:** {result['position_size_percent']:.1f}%")
            if result.get('entry_price') is not None:
                st.write(f"**Entry Price:** ${result['entry_price']:.2f}")
            if result.get('exit_price') is not None:
                st.write(f"**Exit Price:** ${result['exit_price']:.2f}")
            st.write(result['analysis'])
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("🚦 Trading Signal Agent: Not run yet - Click button in sidebar (load stock data first)")
    
    # Regulatory Agent Results
    if 'regulatory_analysis' in st.session_state and st.session_state.regulatory_analysis:
        with st.expander("🏛️ Regulatory Agent Results", expanded=False):
            result = st.session_state.regulatory_analysis
            st.write(result['analysis'])
            st.write(f"**Status:** {result['compliance_status']}")
            st.write(f"**Recommendation:** {result['recommendation']}")
            if result.get('violations'):
                st.write("**Potential Reg M issues:**")
                for violation in result['violations']:
                    st.write(f"- {violation}")
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("🏛️ Regulatory Agent: Not run yet (requires Market Analyst + Strategy Agent)")
    
    # Supervisor Agent Results
    if 'supervisor_analysis' in st.session_state and st.session_state.supervisor_analysis:
        with st.expander("🎯 Supervisor Agent Results", expanded=False):
            result = st.session_state.supervisor_analysis
            st.write(result['analysis'])
            st.write(f"**Final Decision:** {result['decision']}")
            st.write(f"**Confidence:** {result['confidence']:.1%}")
            st.write(f"**Completed:** {result['timestamp'].strftime('%H:%M:%S')}")
    else:
        st.info("🎯 Supervisor Agent: Not run yet (requires ALL other agents)")

    if st.session_state.trend_analysis:
        st.write("**Market Trend Analysis:**")
        for timeframe, analysis in st.session_state.trend_analysis.items():
            st.write(f"- {timeframe}: {analysis['analysis']}")

    if st.session_state.sentiment_analysis:
        st.write("**Sentiment Analysis:**")
        for timeframe, analysis in st.session_state.sentiment_analysis.items():
            st.write(f"- {timeframe}: {analysis['analysis']}")


    # Final supervisor decision
    if st.session_state.decision:
        st.write("---")
        st.write("**🎯 Supervisor Agent Final Decision:**")
        st.write(
            st.session_state.decision.get('decision', 'No decision available'))
        st.write(
            f"**Confidence:** {st.session_state.decision.get('confidence', 0.0):.2f}"
        )

        # Note: PydanticAI agents automatically save decisions using their built-in tools
        # This demonstrates how agents can use storage tools independently
        st.info(
            "💡 **PydanticAI Integration**: The agents automatically saved their decisions using built-in storage tools during analysis!"
        )

# Add a data viewer section at the bottom
st.write("---")
st.subheader("📁 Stored AI Agent Data")

# Show recent decisions in an expandable section
with st.expander("View Recent Agent Decisions", expanded=False):
    try:
        summary = storage.get_all_decisions_summary()

        if summary["total_decisions"] > 0:
            st.write(
                f"**Total Decisions Stored:** {summary['total_decisions']}")
            st.write(f"**Active Agents:** {', '.join(summary['agents'])}")
            st.write(f"**Analyzed Symbols:** {', '.join(summary['symbols'])}")

            st.write("**Recent Decisions:**")
            recent_df = pd.DataFrame(summary["latest_decisions"])
            if len(recent_df) > 0:
                # Format the dataframe for better display
                recent_df['created_at'] = pd.to_datetime(
                    recent_df['created_at']).dt.strftime('%Y-%m-%d %H:%M')
                recent_df['confidence'] = recent_df['confidence'].round(2)
                # Keep full decision text without truncation

                st.dataframe(recent_df[[
                    'symbol', 'agent_name', 'decision', 'confidence',
                    'created_at'
                ]],
                             use_container_width=True,
                             hide_index=True)
        else:
            st.info(
                "No agent decisions stored yet. Run an analysis to see data appear here!"
            )

    except Exception as e:
        st.error(f"Error reading stored data: {str(e)}")

# Show PydanticAI Tools Integration
with st.expander("🛠️ PydanticAI Tools & Agent Actions", expanded=False):
    st.markdown("""
    **Advanced Tool Integration with PydanticAI:**
    
    PydanticAI provides type-safe tools and structured responses that our AI agents use to perform complex analysis:
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **📊 Market Analysis Tools:**
        - `get_stock_data()` - Fetches real-time stock data with technical indicators
        - `calculate_fibonacci_levels()` - Computes retracement levels for entry/exit points  
        - `analyze_market_sentiment()` - Processes price action and volume for sentiment analysis
        - Trading Signal Agent tools: `get_market_data`, `get_fibonacci_analysis`, `get_sentiment_analysis`, `analyze_patterns`
        
        **🏛️ Compliance Tools:**
        - `check_regulation_m_compliance()` - Monitors SEC regulation violations
        - `save_audit_entry()` - Maintains detailed compliance audit trails
        - `get_audit_trail()` - Retrieves historical compliance decisions
        """)

    with col2:
        st.markdown("""
        **💾 Storage & Analysis Tools:**
        - `save_trading_decision()` - Stores agent decisions with confidence scores
        - `analyze_decision_patterns()` - Identifies trends in agent decision-making
        - `get_trading_decisions_summary()` - Provides comprehensive decision analytics
        
        """)


# Show audit trail for compliance review
with st.expander("📋 Audit Trail & Compliance Review", expanded=False):
    try:
        audit_summary = storage.get_audit_summary()

        if audit_summary["total_entries"] > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Audit Entries",
                          audit_summary["total_entries"])
            with col2:
                st.metric("Supervisor Decisions",
                          audit_summary["supervisor_decisions"])
            with col3:
                st.metric("Regulatory Reviews",
                          audit_summary["regulatory_decisions"])

            st.write("**Recent Audit Entries:**")
            audit_trail = storage.get_audit_trail(limit=10)

            if audit_trail:
                audit_df = pd.DataFrame(audit_trail)
                # Format for display
                audit_df['timestamp'] = pd.to_datetime(
                    audit_df['timestamp']).dt.strftime('%Y-%m-%d %H:%M')
                audit_df['confidence'] = audit_df['confidence'].round(2)
                # Keep full rationale text without truncation

                display_columns = [
                    'symbol', 'decision_type', 'action', 'confidence',
                    'compliance_status', 'timestamp'
                ]
                st.dataframe(audit_df[display_columns],
                             use_container_width=True,
                             hide_index=True)

                # Show detailed view for specific symbol
                if st.session_state.symbol:
                    symbol_audit = storage.get_audit_trail(
                        symbol=st.session_state.symbol, limit=5)
                    if symbol_audit:
                        st.write(
                            f"**Detailed Audit for {st.session_state.symbol}:**"
                        )
                        for entry in symbol_audit:
                            with st.container():
                                st.markdown(
                                    f"**{entry['decision_type']}** - {entry['action']} (Confidence: {entry['confidence']:.2f})"
                                )
                                st.text(f"Time: {entry['timestamp']}")
                                
                                # Handle compliance status with NaN checking
                                compliance = entry.get('compliance_status', '')
                                if compliance and str(compliance).lower() not in ['nan', 'none', '']:
                                    st.text(f"Compliance: {compliance}")
                                
                                # Handle blocked trades with NaN checking  
                                blocked = entry.get('blocked_trades', '')
                                if blocked and str(blocked).lower() not in ['nan', 'none', '']:
                                    st.text(f"Blocked Trades: {blocked}")
                                
                                # Handle rationale with NaN checking
                                rationale = entry.get('rationale', '')
                                if rationale and str(rationale).lower() not in ['nan', 'none', '']:
                                    st.text(f"Rationale: {rationale}")
                                st.markdown("---")
        else:
            st.info(
                "No audit entries yet. Run an analysis to create audit trail!")

    except Exception as e:
        st.error(f"Error reading audit trail: {str(e)}")

# Show file locations for educational purposes
with st.expander("📂 Data Storage Information", expanded=False):
    st.markdown("""
    **CSV File Storage:**
    - All AI agent decisions are saved to local CSV files
    - No database required - perfect for learning and development
    - Data persists between sessions
    
    **File Locations:**
    - `data_storage/trading_decisions.csv` - All agent decisions and analysis results
    - `data_storage/trading_signals.csv` - Individual trading signals  
    - `data_storage/screened_stocks.csv` - Stock screening results
    - `data_storage/audit_trail.csv` - **Detailed audit trail for compliance review**
    
    """)

    if st.button("🗑️ Clear All Stored Data"):
        try:
            import os
            files_to_clear = [
                "data_storage/trading_decisions.csv",
                "data_storage/trading_signals.csv",
                "data_storage/screened_stocks.csv",
                "data_storage/audit_trail.csv"
            ]

            for file_path in files_to_clear:
                if os.path.exists(file_path):
                    os.remove(file_path)

            # Reinitialize the storage
            storage._initialize_csv_files()
            st.success("All stored data cleared!")
            st.rerun()
        except Exception as e:
            st.error(f"Error clearing data: {str(e)}")

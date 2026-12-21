"""PydanticAI-based trading agents with enhanced type safety and structured responses"""

import os
from pydantic_ai import Agent, ModelRetry, RunContext
import pandas as pd
from pydantic import BaseModel, ConfigDict
from typing import Optional, Dict, Any
from contextlib import asynccontextmanager
import sys

#TODO: Optional.  Separate the agents into different files and run them as different classes.
#TODO:  Find a way to use TradingSignal and RiskLevel classes in the tools and models.

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from config import Config
from models.trading_models import (
    MarketAnalysisResponse, TradingDecision, SupervisorDecision,
    ComplianceResponse, TradingSignal, RiskLevel
)
from tools.pydantic_market_tools import (
    get_stock_data, calculate_fibonacci_levels, 
    analyze_market_sentiment, check_regulation_m_compliance
)
from tools.pydantic_storage_tools import (
    save_trading_decision, save_audit_entry, get_audit_trail,
    get_trading_decisions_summary, analyze_decision_patterns
)


def _make_fresh_client_model(inner, factory):
    """Wrap an OpenAI model so every model request runs on a brand-new HTTP client.

    Why: the Streamlit app keeps one PydanticTradingAgentSystem in st.cache_resource,
    shared by every rerun and every browser session, and each Agent.run_sync() call runs on
    its own event loop (Streamlit runs each rerun on a worker thread). The HTTP client owned by
    a PydanticAI provider keeps asyncio/anyio primitives (e.g. asyncio.locks.Event) that are
    bound to the loop that first used them. PydanticAI replaces that client when the previous
    loop has stopped, but not while it is still running in another thread, so overlapping runs
    from different Streamlit reruns/sessions could fail with
    RuntimeError: <asyncio.locks.Event ...> is bound to a different event loop.
    Giving each request its own client (created and closed on the loop that uses it) removes
    all sharing of loop-bound state.
    """
    from pydantic_ai.models.wrapper import WrapperModel

    class _FreshClientModel(WrapperModel):
        """Delegates every request to a freshly built model and closes its client afterwards."""

        def __init__(self, wrapped, model_factory):
            super().__init__(wrapped)
            self._model_factory = model_factory

        @asynccontextmanager
        async def _fresh(self):
            model = self._model_factory()
            async with model:  # closes the provider's HTTP client on this same event loop
                yield model

        def _refresh_http_client(self) -> None:
            pass  # nothing shared to refresh

        async def request(self, messages, model_settings, model_request_parameters):
            async with self._fresh() as model:
                return await model.request(messages, model_settings, model_request_parameters)

        @asynccontextmanager
        async def request_stream(self, messages, model_settings, model_request_parameters,
                                 run_context=None):
            async with self._fresh() as model:
                async with model.request_stream(messages, model_settings, model_request_parameters,
                                                run_context) as response_stream:
                    yield response_stream

        async def count_tokens(self, messages, model_settings, model_request_parameters):
            async with self._fresh() as model:
                return await model.count_tokens(messages, model_settings, model_request_parameters)

    return _FreshClientModel(inner, factory)


#This is another way to maintain state in the backend of the program.
class Dependencies(BaseModel):
    """Dependencies for all agents"""
    symbol: Optional[str] = None
    user_context: Optional[str] = None
    data: Optional[pd.DataFrame] = None 

    model_config = ConfigDict(arbitrary_types_allowed=True)

class PydanticTradingAgentSystem:
    """Advanced trading agent system using PydanticAI framework with structured responses"""
    
    def __init__(self, use_openai: bool = True, model: Any = None):
        """Initialize the multi-agent trading system with PydanticAI.

        Args:
            use_openai: kept for backwards compatibility (OpenAI/Vocareum is the only provider).
            model: optional PydanticAI model instance (e.g. TestModel/FunctionModel) used
                instead of the OpenAI model - this is how the agents are tested offline.
        """
        self.model_name = Config.get_model_name()
        self.model = model if model is not None else self._build_model()
        # Create specialized trading agents
        self.agents = self._create_agents()

    def _build_model(self):
        """Build the OpenAI model from OPENAI_API_KEY / OPENAI_API_BASE / OPENAI_MODEL.

        Keys that start with 'voc-' (Udacity Vocareum) are sent to
        https://openai.vocareum.com/v1 automatically. Nothing is hardcoded or printed.
        If no key is configured yet we return a lazy model string so the app still
        starts; the first agent run then reports a clear error.
        """
        api_key = Config.get_openai_api_key()
        if not api_key:
            return f"openai:{self.model_name}"
        try:
            from pydantic_ai.models.openai import OpenAIChatModel
        except ImportError:  # older pydantic-ai releases
            from pydantic_ai.models.openai import OpenAIModel as OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        base_url = Config.get_openai_base_url()

        def build():
            # A new provider (and therefore a new HTTP client) for every model request.
            return OpenAIChatModel(self.model_name,
                                   provider=OpenAIProvider(api_key=api_key, base_url=base_url))

        # Keep one model for inspection (self.model.model_name / base_url); requests go
        # through fresh per-request clients so cached agents are safe across event loops.
        return _make_fresh_client_model(build(), build)

    def _new_agent(self, output_type, **kwargs) -> Agent:
        """Create an Agent on the configured model (model check deferred until the first run)."""
        return Agent(model=self.model, deps_type=Dependencies, output_type=output_type,
                     defer_model_check=True, **kwargs)

    def _create_agents(self):
        """Create specialized trading agents with PydanticAI"""
        
        # Market Data Analyst Agent
        market_agent = self._new_agent(MarketAnalysisResponse)
        
        @market_agent.system_prompt
        def market_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are a Market Data Analyst specializing in technical analysis and market sentiment for {ctx.deps.symbol}.
            
            Your role:
            - Analyze stock data, technical indicators, and market trends
            - Calculate Fibonacci levels and sentiment analysis  
            - Provide clear, data-driven market insights
            - Use available tools to fetch and analyze real market data
            
            Always provide structured analysis with confidence scores and specific recommendations."""
        
        @market_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "1mo") -> str:
            """Get comprehensive stock data with technical indicators"""
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"
        
        @market_agent.tool  
        def get_fibonacci_analysis(ctx: RunContext[Dependencies], lookback_days: int = 20) -> str:
            """Calculate Fibonacci retracement levels and trading signals"""
            fib_data = calculate_fibonacci_levels(ctx.deps.symbol, lookback_days, data=ctx.deps.data)
            return f"Fibonacci analysis: {fib_data.model_dump_json()}"
        
        @market_agent.tool
        def get_sentiment_analysis(ctx: RunContext[Dependencies], timeframe: str = "3d") -> str:
            """Analyze market sentiment using price action and volume"""
            sentiment_data = analyze_market_sentiment(ctx.deps.symbol, timeframe)
            return f"Sentiment analysis: {sentiment_data.model_dump_json()}"
        
        # Strategy & Trading Agent
        strategy_agent = self._new_agent(TradingDecision)
        
        @strategy_agent.system_prompt
        def strategy_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are a Strategy Agent specializing in trading strategy development and signal generation for {ctx.deps.symbol}.
            
            Your role:
            - Develop comprehensive trading strategies using technical analysis
            - Generate buy/sell/hold signals with confidence scores
            - Provide specific entry/exit points and position sizing
            - Save trading decisions for audit purposes
            
            Always provide actionable trading recommendations with clear rationale."""
        
        @strategy_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "1mo") -> str:
            """Get comprehensive stock data with technical indicators"""
            # Works standalone: uses ctx.deps.data when the app provides it, otherwise fetches it.
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"
        
        @strategy_agent.tool
        def get_fibonacci_analysis(ctx: RunContext[Dependencies], lookback_days: int = 20) -> str:
            """Calculate Fibonacci retracement levels and trading signals"""  
            fib_data = calculate_fibonacci_levels(ctx.deps.symbol, lookback_days, data=ctx.deps.data)
            return f"Fibonacci analysis: {fib_data.model_dump_json()}"
        
        @strategy_agent.tool
        def save_strategy_decision(ctx: RunContext[Dependencies], decision: str, confidence: float) -> str:
            """Save trading decision to audit trail"""
            return save_trading_decision(ctx.deps.symbol, decision, confidence, "strategy_agent")
        
        @strategy_agent.tool
        def save_strategy_audit(ctx: RunContext[Dependencies], action: str, confidence: float, rationale: str, risk_level: str = "MEDIUM") -> str:
            """Save detailed strategy audit entry"""
            return save_audit_entry(ctx.deps.symbol, "STRATEGY", action, confidence, rationale, risk_level=risk_level)
        
        # Compliance & Regulatory Agent
        regulatory_agent = self._new_agent(ComplianceResponse)
        
        @regulatory_agent.system_prompt
        def regulatory_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are a Regulatory Compliance Agent specializing in SEC regulations and trading compliance for {ctx.deps.symbol}.
            
            Your role:
            - Ensure all trading decisions comply with SEC Regulation M
            - Identify potential compliance violations
            - Maintain detailed audit trails for regulatory review
            - Block trades when necessary for compliance
            
            Always prioritize regulatory compliance and provide clear explanations for decisions."""
        
        @regulatory_agent.tool
        def check_compliance(ctx: RunContext[Dependencies]) -> str:
            """Check SEC Regulation M compliance for the current symbol"""
            compliance_data = check_regulation_m_compliance(ctx.deps.symbol)
            return f"Compliance analysis: {compliance_data.model_dump_json()}"
        
        @regulatory_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "5d") -> str:
            """Get recent market data for compliance analysis"""
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"
        
        @regulatory_agent.tool
        def save_compliance_audit(ctx: RunContext[Dependencies], action: str, confidence: float, rationale: str, compliance_status: str) -> str:
            """Save compliance audit entry"""
            return save_audit_entry(ctx.deps.symbol, "REGULATORY", action, confidence, rationale, compliance_status=compliance_status)
        
        @regulatory_agent.tool
        def get_audit_history(ctx: RunContext[Dependencies], limit: int = 10) -> str:
            """Get recent audit trail for compliance review"""
            audit_data = get_audit_trail(ctx.deps.symbol, limit)
            return f"Audit trail: {audit_data}"
        
        # Risk Management Agent
        risk_agent = self._new_agent(TradingDecision)
        
        @risk_agent.system_prompt
        def risk_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are a Risk Management Agent specializing in portfolio risk assessment and position sizing for {ctx.deps.symbol}.
            
            Your role:
            - Evaluate market volatility and risk exposure
            - Recommend appropriate position sizing
            - Analyze historical decision patterns for risk insights
            - Provide risk-adjusted trading recommendations
            
            Always prioritize capital preservation and risk-adjusted returns."""
        
        @risk_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "1mo") -> str:
            """Get market data for risk analysis"""
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"
        
        @risk_agent.tool
        def get_sentiment_analysis(ctx: RunContext[Dependencies], timeframe: str = "7d") -> str:
            """Analyze market sentiment for risk assessment"""
            sentiment_data = analyze_market_sentiment(ctx.deps.symbol, timeframe)
            return f"Sentiment analysis: {sentiment_data.model_dump_json()}"
        
        @risk_agent.tool
        def analyze_patterns(ctx: RunContext[Dependencies], lookback_days: int = 30) -> str:
            """Analyze historical trading decision patterns"""
            pattern_data = analyze_decision_patterns(ctx.deps.symbol, lookback_days)
            return f"Decision patterns: {pattern_data}"
        
        @risk_agent.tool
        def save_risk_audit(ctx: RunContext[Dependencies], action: str, confidence: float, rationale: str, risk_level: str) -> str:
            """Save risk assessment audit entry"""
            return save_audit_entry(ctx.deps.symbol, "RISK", action, confidence, rationale, risk_level=risk_level)
        
        # Supervisor Agent
        supervisor_agent = self._new_agent(SupervisorDecision)
        
        @supervisor_agent.system_prompt
        def supervisor_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are the Supervisor Agent, the senior portfolio manager making final trading decisions for {ctx.deps.symbol}.
            
            Your role:
            - Review analysis from all specialized agents
            - Make final trading decisions (BUY/SELL/HOLD)
            - Balance profit potential with risk management and compliance
            - Provide comprehensive rationale for all decisions
            - Maintain detailed audit records
            
            Your decisions are final and must consider all agent inputs, market conditions, and regulatory requirements."""
        
        @supervisor_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "1mo") -> str:
            """Get comprehensive market data for final decision"""
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"
        
        @supervisor_agent.tool
        def get_trading_summary(ctx: RunContext[Dependencies]) -> str:
            """Get summary of all trading decisions"""
            summary_data = get_trading_decisions_summary(ctx.deps.symbol)
            return f"Trading decisions summary: {summary_data}"
        
        @supervisor_agent.tool
        def get_audit_history(ctx: RunContext[Dependencies], limit: int = 20) -> str:
            """Get comprehensive audit trail for decision context"""
            audit_data = get_audit_trail(ctx.deps.symbol, limit)
            return f"Full audit trail: {audit_data}"
        
        @supervisor_agent.tool
        def save_final_decision(ctx: RunContext[Dependencies], action: str, confidence: float, rationale: str, risk_level: str, position_size: str) -> str:
            """Save final supervisor decision to audit trail"""
            return save_audit_entry(ctx.deps.symbol, "SUPERVISOR", action, confidence, rationale, 
                                  risk_level=risk_level, position_size=position_size)
        
        # Trading Signal Agent (new typed agent - rubric task "Option A")
        # Output is a validated TradingDecision whose `decision` field is the TradingSignal
        # enum (BUY/SELL/HOLD) and whose `risk_level` field is the RiskLevel enum.
        signal_agent = self._new_agent(TradingDecision)

        @signal_agent.system_prompt
        def signal_system_prompt(ctx: RunContext[Dependencies]) -> str:
            return f"""You are a Trading Signal Agent that turns technical evidence into one clear trading signal for {ctx.deps.symbol}.

            Rules:
            - The \"decision\" field MUST be exactly one TradingSignal value: {", ".join(s.value for s in TradingSignal)}.
            - The \"risk_level\" field MUST be exactly one RiskLevel value: {", ".join(r.value for r in RiskLevel)}.
            - Call get_market_data, get_fibonacci_analysis and get_sentiment_analysis before deciding, and use analyze_patterns to check prior decisions.
            - confidence is between 0 and 1; position_size_percent is between 0 and 100.
            - Use BUY only for a bullish setup, SELL only for a bearish setup, and HOLD when the evidence is mixed.
            - The rationale must cite the specific indicator values you used. Never invent data."""

        @signal_agent.tool
        def get_market_data(ctx: RunContext[Dependencies], period: str = "1mo") -> str:
            """Get stock data with technical indicators (RSI, MACD, Bollinger Bands)"""
            stock_data = get_stock_data(ctx.deps.symbol, period, data=ctx.deps.data)
            return f"Stock data retrieved: {stock_data.model_dump_json()}"

        @signal_agent.tool
        def get_fibonacci_analysis(ctx: RunContext[Dependencies], lookback_days: int = 20) -> str:
            """Calculate Fibonacci retracement levels and the signal they imply"""
            fib_data = calculate_fibonacci_levels(ctx.deps.symbol, lookback_days, data=ctx.deps.data)
            return f"Fibonacci analysis: {fib_data.model_dump_json()}"

        @signal_agent.tool
        def get_sentiment_analysis(ctx: RunContext[Dependencies], timeframe: str = "3d") -> str:
            """Analyze market sentiment using price action and volume"""
            sentiment_data = analyze_market_sentiment(ctx.deps.symbol, timeframe)
            return f"Sentiment analysis: {sentiment_data.model_dump_json()}"

        @signal_agent.tool
        def analyze_patterns(ctx: RunContext[Dependencies], lookback_days: int = 30) -> str:
            """Analyze historical trading decision patterns for this symbol"""
            pattern_data = analyze_decision_patterns(ctx.deps.symbol, lookback_days)
            return f"Decision patterns: {pattern_data}"

        @signal_agent.output_validator
        def validate_signal(ctx: RunContext[Dependencies], output: TradingDecision) -> TradingDecision:
            """Keep the symbol consistent with the UI and the enums strictly typed."""
            if output.symbol.upper() != (ctx.deps.symbol or "").upper():
                output.symbol = ctx.deps.symbol
            if not isinstance(output.decision, TradingSignal) or not isinstance(output.risk_level, RiskLevel):
                raise ModelRetry("decision must be BUY/SELL/HOLD and risk_level LOW/MEDIUM/HIGH")
            return output

        return {
            "market_analyst": market_agent,
            "strategy_agent": strategy_agent,
            "regulatory_agent": regulatory_agent,
            "risk_manager": risk_agent,
            "supervisor": supervisor_agent,
            "trading_signal_agent": signal_agent
        }
    
    def run_market_analysis(self, symbol: str, data : pd.DataFrame,
                            include_strategy_and_risk: bool = True) -> Dict[str, Any]:
        """Run market analysis with the Market Analyst agent.

        By default (backwards compatible) the Strategy and Risk agents also run. The Streamlit
        app passes include_strategy_and_risk=False because those agents now run on their own
        via run_strategy_analysis() / run_risk_analysis().
        """
        try:
            deps = Dependencies(symbol=symbol, data=data)
            results = {}
            
            # Market Analysis
            market_prompt = f"""
            Analyze the market data for {symbol}. Please:
            1. Get current stock data with technical indicators using the get_market_data tool
            2. Calculate Fibonacci retracement levels using get_fibonacci_analysis tool
            3. Analyze market sentiment using get_sentiment_analysis tool for multiple timeframes
            4. Provide a comprehensive market analysis with confidence scores
            
            Focus on actionable insights including price trends, volume patterns, technical signal strength, and sentiment indicators.
            Return a structured MarketAnalysisResponse with your complete analysis.
            """
            
            market_result = self.agents["market_analyst"].run_sync(market_prompt, deps=deps)
            results["market_analysis"] = {
                "agent": "market_analyst",
                "analysis": market_result.output,
                "confidence": market_result.output.overall_confidence if hasattr(market_result.output, 'overall_confidence') else 0.8
            }
            
            if not include_strategy_and_risk:
                return results

            # Strategy Analysis
            strategy_prompt = f"""
            Based on market data for {symbol}, develop comprehensive trading strategies:
            1. Get current stock data and Fibonacci levels using available tools
            2. Analyze MACD crossovers, Bollinger Band signals, and momentum indicators
            3. Generate a specific trading signal (BUY/SELL/HOLD) with confidence score
            4. Provide entry/exit points and position sizing recommendations
            5. Save your trading decision using save_strategy_decision tool
            6. Create an audit entry using save_strategy_audit tool
            
            Return a structured TradingDecision with specific recommendations.
            """
            strategy_result = self.agents["strategy_agent"].run_sync(strategy_prompt, deps=deps)
            results["strategy_analysis"] = {
                "agent": "strategy_agent", 
                "analysis": strategy_result.output,
                "confidence": strategy_result.output.confidence if hasattr(strategy_result.output, 'confidence') else 0.75
            }
            
            # Risk Assessment
            risk_prompt = f"""
            Assess the risk profile for trading {symbol}:
            1. Get market data and sentiment analysis using available tools
            2. Analyze recent volatility and price patterns
            3. Review historical decision patterns using analyze_patterns tool
            4. Evaluate market sentiment and potential risks
            5. Recommend position sizing and risk management measures
            6. Save risk assessment using save_risk_audit tool
            
            Return a structured TradingDecision focused on risk management.
            """
            
            risk_result = self.agents["risk_manager"].run_sync(risk_prompt, deps=deps)
            results["risk_analysis"] = {
                "agent": "risk_manager",
                "analysis": risk_result.output, 
                "confidence": risk_result.output.confidence if hasattr(risk_result.output, 'confidence') else 0.85
            }
            
            return results
            
        except Exception as e:
            print(f"Error in market analysis: {str(e)}")
            return {"error": str(e)}
    
    def run_strategy_analysis(self, symbol: str, data : pd.DataFrame) -> Dict[str, Any]:
        """Run the Strategy agent on its own (it does not depend on the Market Analyst run)"""
        try:
            deps = Dependencies(symbol=symbol, data=data)
            results = {}
            
            # Always run Strategy and Risk agents for complete analysis
            # Strategy Analysis
            strategy_prompt = f"""
            Based on market data for {symbol}, develop comprehensive trading strategies:
            1. Get current stock data and Fibonacci levels using available tools
            2. Analyze MACD crossovers, Bollinger Band signals, and momentum indicators
            3. Generate a specific trading signal (BUY/SELL/HOLD) with confidence score
            4. Provide entry/exit points and position sizing recommendations
            5. Save your trading decision using save_strategy_decision tool
            6. Create an audit entry using save_strategy_audit tool
            
            Return a structured TradingDecision with specific recommendations.
            """
            
            strategy_result = self.agents["strategy_agent"].run_sync(strategy_prompt, deps=deps)
            results["strategy_analysis"] = {
                "agent": "strategy_agent", 
                "analysis": strategy_result.output,
                "confidence": strategy_result.output.confidence if hasattr(strategy_result.output, 'confidence') else 0.75
            }
            
            return results
            
        except Exception as e:
            print(f"Error in strategy analysis: {str(e)}")
            return {"error": str(e)}

    def run_risk_analysis(self, symbol: str, data : pd.DataFrame) -> Dict[str, Any]:
        """Run the Risk Manager agent on its own (it does not depend on the Market Analyst run)"""
        try:
            deps = Dependencies(symbol=symbol, data=data)
            risk_prompt = f"""
            Assess the risk profile for trading {symbol}:
            1. Get market data and sentiment analysis using available tools
            2. Analyze recent volatility and price patterns
            3. Review historical decision patterns using analyze_patterns tool
            4. Evaluate market sentiment and potential risks
            5. Recommend position sizing and risk management measures
            6. Save risk assessment using save_risk_audit tool
            
            Return a structured TradingDecision focused on risk management.
            """
            risk_result = self.agents["risk_manager"].run_sync(risk_prompt, deps=deps)
            return {
                "risk_analysis": {
                    "agent": "risk_manager",
                    "analysis": risk_result.output,
                    "confidence": risk_result.output.confidence
                }
            }
        except Exception as e:
            print(f"Error in risk analysis: {str(e)}")
            return {"error": str(e)}

    def run_trading_signal_analysis(self, symbol: str, data : pd.DataFrame = None) -> Dict[str, Any]:
        """Run the Trading Signal agent and return a validated TradingDecision.

        The agent's output_type is TradingDecision, so the BUY/SELL/HOLD signal and the
        LOW/MEDIUM/HIGH risk level are enum-validated by Pydantic before they reach the UI.
        """
        try:
            deps = Dependencies(symbol=symbol, data=data)
            signal_prompt = f"""
            Generate a trading signal for {symbol}:
            1. Get stock data and technical indicators using the get_market_data tool
            2. Get Fibonacci retracement levels using the get_fibonacci_analysis tool
            3. Get short-term sentiment using the get_sentiment_analysis tool
            4. Check previous decisions with the analyze_patterns tool
            5. Decide exactly one signal: BUY, SELL or HOLD, and a risk level: LOW, MEDIUM or HIGH
            6. Give a confidence (0-1), a position size percent (0-100), entry and exit prices, and a
               rationale that cites the specific indicator values you used

            Return a structured TradingDecision.
            """
            signal_result = self.agents["trading_signal_agent"].run_sync(signal_prompt, deps=deps)
            decision = signal_result.output
            return {
                "agent": "trading_signal_agent",
                "analysis": decision,
                "signal": decision.decision.value,
                "risk_level": decision.risk_level.value,
                "confidence": decision.confidence
            }
        except Exception as e:
            print(f"Error in trading signal analysis: {str(e)}")
            return {"error": str(e)}
        
    def run_regulatory_compliance(self, symbol: str, trading_signals: Dict, data : pd.DataFrame = None) -> Dict[str, Any]:
        """Run regulatory compliance check with PydanticAI"""
        try:
            deps = Dependencies(symbol=symbol, data=data)
            
            compliance_prompt = f"""
            Perform comprehensive SEC Regulation M compliance check for {symbol}:
            1. Use check_compliance tool to analyze current compliance status
            2. Get recent market data for volume and price pattern analysis
            3. Review audit history using get_audit_history tool for context
            4. Analyze trading signals for potential violations: {trading_signals}
            5. Determine if any trades should be blocked for compliance reasons
            6. Save detailed compliance analysis using save_compliance_audit tool
            7. Provide clear recommendation: APPROVED, PROCEED_WITH_CAUTION, or BLOCK_TRADES
            
            Return a structured ComplianceResponse with detailed compliance analysis.
            """
            
            compliance_result = self.agents["regulatory_agent"].run_sync(compliance_prompt, deps=deps)
            
            return {
                "agent": "regulatory_agent",
                "analysis": compliance_result.output,
                "compliance_check": True
            }
            
        except Exception as e:
            print(f"Error in compliance check: {str(e)}")
            return {"error": str(e), "compliance_check": False}
    
    def run_supervisor_decision(self, symbol: str, all_analysis: Dict) -> Dict[str, Any]:
        """Run final supervisor decision with comprehensive analysis"""
        try:
            deps = Dependencies(symbol=symbol)
            
            # Prepare context from all agents
            context_summary = self._prepare_supervisor_context(all_analysis)
            
            supervisor_prompt = f"""
            As the senior portfolio manager, make the final trading decision for {symbol}.
            
            Agent Analysis Summary:
            {context_summary}
            
            Please:
            1. Get current market data using get_market_data tool for final confirmation
            2. Review trading decisions summary using get_trading_summary tool
            3. Check comprehensive audit history using get_audit_history tool
            4. Consider all agent recommendations, market conditions, and regulatory compliance
            5. Make a final trading decision (BUY/SELL/HOLD) with specific reasoning
            6. Determine appropriate risk level and position size percentage
            7. Save your final decision using save_final_decision tool
            8. Provide clear rationale explaining how you balanced different agent inputs
            
            Return a structured SupervisorDecision with your final recommendation and comprehensive rationale.
            """
            
            supervisor_result = self.agents["supervisor"].run_sync(supervisor_prompt, deps=deps)
            
            return {
                "agent": "supervisor",
                "decision": supervisor_result.output,
                "final_decision": True,
                "confidence": supervisor_result.output.confidence if hasattr(supervisor_result.output, 'confidence') else 0.90
            }
            
        except Exception as e:
            print(f"Error in supervisor decision: {str(e)}")
            return {"error": str(e), "final_decision": False}
    
    def _prepare_supervisor_context(self, all_analysis: Dict) -> str:
        """Prepare summary context for supervisor agent"""
        context = []
        
        for analysis_type, data in all_analysis.items():
            if isinstance(data, dict) and "analysis" in data:
                agent_name = data.get("agent", "unknown")
                analysis_data = data["analysis"]
                
                # Handle structured Pydantic responses
                if hasattr(analysis_data, 'model_dump'):
                    analysis_text = str(analysis_data.model_dump())
                else:
                    analysis_text = str(analysis_data)
                    
                context.append(f"\n{analysis_type.upper()} ({agent_name}):\n{analysis_text}")
        
        return "\n".join(context)
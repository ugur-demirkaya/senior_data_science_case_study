from dependency_injector import containers, providers
from config.settings import Settings
from src.data.loader import DataLoader
from src.data.profiler import DataProfiler
from src.features.engineer import FeatureEngineer
from src.anomaly.engine import AnomalyEngine
from src.context.engine import ContextEngine
from src.rules.engine import RuleEngine
from src.rag.pipeline import RAGPipeline
from src.agents.orchestrator import Orchestrator


class Container(containers.DeclarativeContainer):
    config = providers.Singleton(Settings)

    data_loader = providers.Singleton(
        DataLoader,
        settings=config,
    )

    data_profiler = providers.Singleton(
        DataProfiler,
        settings=config,
    )

    feature_engineer = providers.Singleton(
        FeatureEngineer,
        settings=config,
    )

    anomaly_engine = providers.Singleton(
        AnomalyEngine,
        settings=config,
    )

    context_engine = providers.Singleton(
        ContextEngine,
        settings=config,
    )

    rule_engine = providers.Singleton(
        RuleEngine,
        settings=config,
    )

    rag_pipeline = providers.Singleton(
        RAGPipeline,
        settings=config,
    )

    orchestrator = providers.Singleton(
        Orchestrator,
        settings=config,
        data_loader=data_loader,
        data_profiler=data_profiler,
        feature_engineer=feature_engineer,
        anomaly_engine=anomaly_engine,
        context_engine=context_engine,
        rule_engine=rule_engine,
        rag_pipeline=rag_pipeline,
    )

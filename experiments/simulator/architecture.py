"""
Architecture Templates for Microservice Simulation

Implements 15 architecture templates from the experiment plan:
- E-commerce (3): Product catalog, cart, checkout
- Data Pipeline (3): ETL, streaming, batch
- API Gateway (2): Public API, internal API
- ML Serving (2): Real-time, batch inference
- Streaming (2): Event processing, analytics
- Hybrid (3): Complex multi-pattern
"""

from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from enum import Enum
import yaml

from .services import ServiceType, ServiceConfig, create_service, Service


class ArchitectureCategory(Enum):
    ECOMMERCE = "ecommerce"
    DATA_PIPELINE = "data_pipeline"
    API_GATEWAY = "api_gateway"
    ML_SERVING = "ml_serving"
    STREAMING = "streaming"
    HYBRID = "hybrid"


@dataclass
class ServiceDefinition:
    """Definition of a service within an architecture"""
    service_id: str
    service_type: ServiceType
    config: ServiceConfig = field(default_factory=ServiceConfig)
    dependencies: List[str] = field(default_factory=list)


@dataclass
class ArchitectureTemplate:
    """Template defining a microservice architecture"""
    template_id: str
    name: str
    category: ArchitectureCategory
    description: str
    services: List[ServiceDefinition] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "template_id": self.template_id,
            "name": self.name,
            "category": self.category.value,
            "description": self.description,
            "services": [
                {
                    "service_id": s.service_id,
                    "service_type": s.service_type.value,
                    "dependencies": s.dependencies,
                    "config": {
                        "replicas": s.config.replicas,
                        "cpu_limit": s.config.cpu_limit,
                        "mem_limit": s.config.mem_limit
                    }
                }
                for s in self.services
            ],
            "metadata": self.metadata
        }

    def get_service_ids(self) -> List[str]:
        return [s.service_id for s in self.services]


class Architecture:
    """Instantiated architecture from a template"""

    def __init__(self, template: ArchitectureTemplate):
        self.template = template
        self.services: Dict[str, Service] = {}
        self._instantiate()

    def _instantiate(self):
        """Create service instances from template"""
        for svc_def in self.template.services:
            service = create_service(
                service_id=svc_def.service_id,
                service_type=svc_def.service_type,
                config=svc_def.config,
                dependencies=svc_def.dependencies
            )
            self.services[svc_def.service_id] = service

    def get_dependency_graph(self) -> Dict[str, List[str]]:
        """Return dependency graph as adjacency list"""
        graph = {}
        for svc_id, service in self.services.items():
            graph[svc_id] = service.dependencies
        return graph

    def get_reverse_dependencies(self) -> Dict[str, List[str]]:
        """Return reverse dependency graph (dependents)"""
        reverse = {svc_id: [] for svc_id in self.services}
        for svc_id, service in self.services.items():
            for dep in service.dependencies:
                if dep in reverse:
                    reverse[dep].append(svc_id)
        return reverse

    def get_critical_path(self) -> List[str]:
        """Return the critical path through the architecture"""
        # Find entry points (services with no dependents)
        reverse_deps = self.get_reverse_dependencies()
        entry_points = [s for s, deps in reverse_deps.items() if not deps]

        if not entry_points:
            return list(self.services.keys())

        # BFS to find longest path
        longest_path = []
        for entry in entry_points:
            path = self._find_longest_path(entry)
            if len(path) > len(longest_path):
                longest_path = path

        return longest_path

    def _find_longest_path(self, start: str) -> List[str]:
        """Find longest path from start using DFS"""
        if start not in self.services:
            return []

        service = self.services[start]
        if not service.dependencies:
            return [start]

        longest = []
        for dep in service.dependencies:
            path = self._find_longest_path(dep)
            if len(path) > len(longest):
                longest = path

        return [start] + longest


class ArchitectureTemplateLibrary:
    """Library of all 15 architecture templates"""

    def __init__(self):
        self.templates: Dict[str, ArchitectureTemplate] = {}
        self._create_all_templates()

    def _create_all_templates(self):
        """Create all 15 architecture templates"""
        # E-commerce architectures (3)
        self._create_ecommerce_templates()

        # Data Pipeline architectures (3)
        self._create_data_pipeline_templates()

        # API Gateway architectures (2)
        self._create_api_gateway_templates()

        # ML Serving architectures (2)
        self._create_ml_serving_templates()

        # Streaming architectures (2)
        self._create_streaming_templates()

        # Hybrid architectures (3)
        self._create_hybrid_templates()

    def _create_ecommerce_templates(self):
        """Create 3 e-commerce architecture templates"""

        # E-commerce 1: Product Catalog
        self.templates["ecommerce_catalog"] = ArchitectureTemplate(
            template_id="ecommerce_catalog",
            name="E-commerce Product Catalog",
            category=ArchitectureCategory.ECOMMERCE,
            description="Product catalog with search, caching, and database",
            services=[
                ServiceDefinition(
                    service_id="api_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["product_service"]
                ),
                ServiceDefinition(
                    service_id="product_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["product_db", "product_cache"]
                ),
                ServiceDefinition(
                    service_id="product_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="product_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="search_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["product_db"]
                )
            ]
        )

        # E-commerce 2: Shopping Cart
        self.templates["ecommerce_cart"] = ArchitectureTemplate(
            template_id="ecommerce_cart",
            name="E-commerce Shopping Cart",
            category=ArchitectureCategory.ECOMMERCE,
            description="Shopping cart with session management and inventory",
            services=[
                ServiceDefinition(
                    service_id="api_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["cart_service"]
                ),
                ServiceDefinition(
                    service_id="cart_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["cart_db", "session_cache", "inventory_service"]
                ),
                ServiceDefinition(
                    service_id="cart_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="session_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="inventory_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["inventory_db"]
                ),
                ServiceDefinition(
                    service_id="inventory_db",
                    service_type=ServiceType.DATABASE
                )
            ]
        )

        # E-commerce 3: Checkout Flow
        self.templates["ecommerce_checkout"] = ArchitectureTemplate(
            template_id="ecommerce_checkout",
            name="E-commerce Checkout",
            category=ArchitectureCategory.ECOMMERCE,
            description="Checkout with payment processing and order management",
            services=[
                ServiceDefinition(
                    service_id="api_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["checkout_service"]
                ),
                ServiceDefinition(
                    service_id="checkout_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["payment_service", "order_service", "cart_cache"]
                ),
                ServiceDefinition(
                    service_id="payment_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["payment_queue"]
                ),
                ServiceDefinition(
                    service_id="payment_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="order_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["order_db"]
                ),
                ServiceDefinition(
                    service_id="order_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="cart_cache",
                    service_type=ServiceType.CACHE
                )
            ]
        )

    def _create_data_pipeline_templates(self):
        """Create 3 data pipeline architecture templates"""

        # Data Pipeline 1: ETL
        self.templates["pipeline_etl"] = ArchitectureTemplate(
            template_id="pipeline_etl",
            name="ETL Data Pipeline",
            category=ArchitectureCategory.DATA_PIPELINE,
            description="Extract-Transform-Load pipeline with staging",
            services=[
                ServiceDefinition(
                    service_id="extractor",
                    service_type=ServiceType.WORKER,
                    dependencies=["source_db", "staging_queue"]
                ),
                ServiceDefinition(
                    service_id="source_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="staging_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="transformer",
                    service_type=ServiceType.WORKER,
                    dependencies=["staging_queue", "transform_cache"]
                ),
                ServiceDefinition(
                    service_id="transform_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="loader",
                    service_type=ServiceType.WORKER,
                    dependencies=["target_db"]
                ),
                ServiceDefinition(
                    service_id="target_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                )
            ]
        )

        # Data Pipeline 2: Streaming
        self.templates["pipeline_streaming"] = ArchitectureTemplate(
            template_id="pipeline_streaming",
            name="Streaming Data Pipeline",
            category=ArchitectureCategory.DATA_PIPELINE,
            description="Real-time streaming data processing",
            services=[
                ServiceDefinition(
                    service_id="ingestion_lb",
                    service_type=ServiceType.LOAD_BALANCER,
                    dependencies=["ingest_worker"]
                ),
                ServiceDefinition(
                    service_id="ingest_worker",
                    service_type=ServiceType.WORKER,
                    dependencies=["stream_queue"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="stream_queue",
                    service_type=ServiceType.MESSAGE_QUEUE,
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="stream_processor",
                    service_type=ServiceType.WORKER,
                    dependencies=["stream_queue", "state_cache"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="state_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="sink_worker",
                    service_type=ServiceType.WORKER,
                    dependencies=["sink_db"]
                ),
                ServiceDefinition(
                    service_id="sink_db",
                    service_type=ServiceType.DATABASE
                )
            ]
        )

        # Data Pipeline 3: Batch
        self.templates["pipeline_batch"] = ArchitectureTemplate(
            template_id="pipeline_batch",
            name="Batch Processing Pipeline",
            category=ArchitectureCategory.DATA_PIPELINE,
            description="Scheduled batch data processing",
            services=[
                ServiceDefinition(
                    service_id="scheduler",
                    service_type=ServiceType.WORKER,
                    dependencies=["job_queue"]
                ),
                ServiceDefinition(
                    service_id="job_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="batch_worker",
                    service_type=ServiceType.WORKER,
                    dependencies=["job_queue", "data_db"],
                    config=ServiceConfig(replicas=5)
                ),
                ServiceDefinition(
                    service_id="data_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="result_cache",
                    service_type=ServiceType.CACHE
                )
            ]
        )

    def _create_api_gateway_templates(self):
        """Create 2 API gateway architecture templates"""

        # API Gateway 1: Public API
        self.templates["api_public"] = ArchitectureTemplate(
            template_id="api_public",
            name="Public API Gateway",
            category=ArchitectureCategory.API_GATEWAY,
            description="Public-facing API with rate limiting and auth",
            services=[
                ServiceDefinition(
                    service_id="public_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["auth_service", "rate_limiter"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="auth_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["auth_db", "token_cache"]
                ),
                ServiceDefinition(
                    service_id="auth_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="token_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="rate_limiter",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="backend_lb",
                    service_type=ServiceType.LOAD_BALANCER,
                    dependencies=["backend_service"]
                ),
                ServiceDefinition(
                    service_id="backend_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["backend_db"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="backend_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                )
            ]
        )

        # API Gateway 2: Internal API
        self.templates["api_internal"] = ArchitectureTemplate(
            template_id="api_internal",
            name="Internal API Gateway",
            category=ArchitectureCategory.API_GATEWAY,
            description="Internal microservice API gateway",
            services=[
                ServiceDefinition(
                    service_id="internal_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["service_a", "service_b", "service_c"]
                ),
                ServiceDefinition(
                    service_id="service_a",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["shared_db", "shared_cache"]
                ),
                ServiceDefinition(
                    service_id="service_b",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["shared_db", "service_a"]
                ),
                ServiceDefinition(
                    service_id="service_c",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["shared_cache"]
                ),
                ServiceDefinition(
                    service_id="shared_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="shared_cache",
                    service_type=ServiceType.CACHE
                )
            ]
        )

    def _create_ml_serving_templates(self):
        """Create 2 ML serving architecture templates"""

        # ML Serving 1: Real-time
        self.templates["ml_realtime"] = ArchitectureTemplate(
            template_id="ml_realtime",
            name="Real-time ML Serving",
            category=ArchitectureCategory.ML_SERVING,
            description="Low-latency ML inference service",
            services=[
                ServiceDefinition(
                    service_id="ml_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["inference_lb"]
                ),
                ServiceDefinition(
                    service_id="inference_lb",
                    service_type=ServiceType.LOAD_BALANCER,
                    dependencies=["inference_service"]
                ),
                ServiceDefinition(
                    service_id="inference_service",
                    service_type=ServiceType.ML_INFERENCE,
                    dependencies=["feature_cache", "model_store"],
                    config=ServiceConfig(replicas=4)
                ),
                ServiceDefinition(
                    service_id="feature_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="model_store",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="prediction_logger",
                    service_type=ServiceType.WORKER,
                    dependencies=["log_queue"]
                ),
                ServiceDefinition(
                    service_id="log_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                )
            ]
        )

        # ML Serving 2: Batch Inference
        self.templates["ml_batch"] = ArchitectureTemplate(
            template_id="ml_batch",
            name="Batch ML Inference",
            category=ArchitectureCategory.ML_SERVING,
            description="High-throughput batch ML processing",
            services=[
                ServiceDefinition(
                    service_id="batch_api",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["job_queue"]
                ),
                ServiceDefinition(
                    service_id="job_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="batch_inference",
                    service_type=ServiceType.ML_INFERENCE,
                    dependencies=["model_store", "result_db"],
                    config=ServiceConfig(replicas=8)
                ),
                ServiceDefinition(
                    service_id="model_store",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="result_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="result_cache",
                    service_type=ServiceType.CACHE
                )
            ]
        )

    def _create_streaming_templates(self):
        """Create 2 streaming architecture templates"""

        # Streaming 1: Event Processing
        self.templates["streaming_events"] = ArchitectureTemplate(
            template_id="streaming_events",
            name="Event Processing System",
            category=ArchitectureCategory.STREAMING,
            description="Real-time event processing and routing",
            services=[
                ServiceDefinition(
                    service_id="event_ingestion",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["event_queue"]
                ),
                ServiceDefinition(
                    service_id="event_queue",
                    service_type=ServiceType.MESSAGE_QUEUE,
                    config=ServiceConfig(replicas=5)
                ),
                ServiceDefinition(
                    service_id="event_router",
                    service_type=ServiceType.WORKER,
                    dependencies=["event_queue", "routing_cache"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="routing_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="event_processor",
                    service_type=ServiceType.WORKER,
                    dependencies=["event_db"],
                    config=ServiceConfig(replicas=5)
                ),
                ServiceDefinition(
                    service_id="event_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                )
            ]
        )

        # Streaming 2: Analytics
        self.templates["streaming_analytics"] = ArchitectureTemplate(
            template_id="streaming_analytics",
            name="Streaming Analytics",
            category=ArchitectureCategory.STREAMING,
            description="Real-time analytics and aggregation",
            services=[
                ServiceDefinition(
                    service_id="analytics_lb",
                    service_type=ServiceType.LOAD_BALANCER,
                    dependencies=["collector"]
                ),
                ServiceDefinition(
                    service_id="collector",
                    service_type=ServiceType.WORKER,
                    dependencies=["metrics_queue"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="metrics_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="aggregator",
                    service_type=ServiceType.WORKER,
                    dependencies=["metrics_queue", "aggregation_cache"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="aggregation_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="timeseries_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="dashboard_api",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["timeseries_db", "aggregation_cache"]
                )
            ]
        )

    def _create_hybrid_templates(self):
        """Create 3 hybrid architecture templates"""

        # Hybrid 1: E-commerce + ML
        self.templates["hybrid_ecommerce_ml"] = ArchitectureTemplate(
            template_id="hybrid_ecommerce_ml",
            name="E-commerce with ML Recommendations",
            category=ArchitectureCategory.HYBRID,
            description="E-commerce platform with ML-powered recommendations",
            services=[
                ServiceDefinition(
                    service_id="api_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["product_service", "recommendation_service"]
                ),
                ServiceDefinition(
                    service_id="product_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["product_db", "product_cache"]
                ),
                ServiceDefinition(
                    service_id="product_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="product_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="recommendation_service",
                    service_type=ServiceType.ML_INFERENCE,
                    dependencies=["user_features", "model_store"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="user_features",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="model_store",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="event_collector",
                    service_type=ServiceType.WORKER,
                    dependencies=["event_queue"]
                ),
                ServiceDefinition(
                    service_id="event_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                )
            ]
        )

        # Hybrid 2: API + Streaming
        self.templates["hybrid_api_streaming"] = ArchitectureTemplate(
            template_id="hybrid_api_streaming",
            name="API with Event Streaming",
            category=ArchitectureCategory.HYBRID,
            description="API gateway with async event processing",
            services=[
                ServiceDefinition(
                    service_id="public_api",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["sync_handler", "async_handler"]
                ),
                ServiceDefinition(
                    service_id="sync_handler",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["main_db", "cache"]
                ),
                ServiceDefinition(
                    service_id="main_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="async_handler",
                    service_type=ServiceType.WORKER,
                    dependencies=["event_queue"]
                ),
                ServiceDefinition(
                    service_id="event_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="event_processor",
                    service_type=ServiceType.WORKER,
                    dependencies=["event_queue", "event_db"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="event_db",
                    service_type=ServiceType.DATABASE
                )
            ]
        )

        # Hybrid 3: Enterprise (complex)
        self.templates["hybrid_enterprise"] = ArchitectureTemplate(
            template_id="hybrid_enterprise",
            name="Enterprise Hybrid Architecture",
            category=ArchitectureCategory.HYBRID,
            description="Complex enterprise system with multiple patterns",
            services=[
                ServiceDefinition(
                    service_id="edge_lb",
                    service_type=ServiceType.LOAD_BALANCER,
                    dependencies=["api_gateway"]
                ),
                ServiceDefinition(
                    service_id="api_gateway",
                    service_type=ServiceType.API_GATEWAY,
                    dependencies=["auth_service", "core_service", "analytics_service"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="auth_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["auth_db", "session_cache"]
                ),
                ServiceDefinition(
                    service_id="auth_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="session_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="core_service",
                    service_type=ServiceType.WEB_SERVER,
                    dependencies=["core_db", "core_cache", "notification_queue"],
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="core_db",
                    service_type=ServiceType.DATABASE,
                    config=ServiceConfig(replicas=3)
                ),
                ServiceDefinition(
                    service_id="core_cache",
                    service_type=ServiceType.CACHE
                ),
                ServiceDefinition(
                    service_id="notification_queue",
                    service_type=ServiceType.MESSAGE_QUEUE
                ),
                ServiceDefinition(
                    service_id="notification_worker",
                    service_type=ServiceType.WORKER,
                    dependencies=["notification_queue"],
                    config=ServiceConfig(replicas=2)
                ),
                ServiceDefinition(
                    service_id="analytics_service",
                    service_type=ServiceType.ML_INFERENCE,
                    dependencies=["analytics_db", "feature_cache"]
                ),
                ServiceDefinition(
                    service_id="analytics_db",
                    service_type=ServiceType.DATABASE
                ),
                ServiceDefinition(
                    service_id="feature_cache",
                    service_type=ServiceType.CACHE
                )
            ]
        )

    def get_template(self, template_id: str) -> Optional[ArchitectureTemplate]:
        """Get a template by ID"""
        return self.templates.get(template_id)

    def get_templates_by_category(
        self,
        category: ArchitectureCategory
    ) -> List[ArchitectureTemplate]:
        """Get all templates in a category"""
        return [t for t in self.templates.values() if t.category == category]

    def get_all_templates(self) -> List[ArchitectureTemplate]:
        """Get all templates"""
        return list(self.templates.values())

    def get_held_out_templates(self) -> List[str]:
        """Return IDs of held-out architectures for generalization testing"""
        return ["ml_batch", "streaming_analytics", "hybrid_enterprise"]

    def export_to_yaml(self, output_dir: str):
        """Export all templates to YAML files"""
        import os
        os.makedirs(output_dir, exist_ok=True)

        for template_id, template in self.templates.items():
            filepath = os.path.join(output_dir, f"{template_id}.yaml")
            with open(filepath, 'w') as f:
                yaml.dump(template.to_dict(), f, default_flow_style=False)

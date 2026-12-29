from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig


config = TemplateMinerConfig()

config.drain_sim_th = 0.6
config.drain_depth = 4
config.drain_max_children = 100

miner = TemplateMiner(config=config)

logs = [
    "ERROR Deployment failed for payment-service",
    "ERROR Deployment failed for account-service",
    "ERROR Deployment failed for auth-service",
    "INFO Starting database migration"
]

for log in logs:
    result = miner.add_log_message(log)
    print(result)
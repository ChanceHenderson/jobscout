"""Source adapters. Each module exposes one adapter class; ADAPTERS maps
the CLI-facing source name to its class. ATS adapters crawl companies from
the registry; aggregator adapters query by search term."""
from __future__ import annotations

from .adzuna import AdzunaAdapter
from .ashby import AshbyAdapter
from .greenhouse import GreenhouseAdapter
from .jobspy_source import JobSpyAdapter
from .lever import LeverAdapter
from .remoteok import RemoteOKAdapter
from .remotive import RemotiveAdapter
from .smartrecruiters import SmartRecruitersAdapter
from .weworkremotely import WeWorkRemotelyAdapter

ADAPTERS = {
    "greenhouse": GreenhouseAdapter,
    "lever": LeverAdapter,
    "ashby": AshbyAdapter,
    "smartrecruiters": SmartRecruitersAdapter,
    "remoteok": RemoteOKAdapter,
    "weworkremotely": WeWorkRemotelyAdapter,
    "remotive": RemotiveAdapter,
    "adzuna": AdzunaAdapter,
    "jobspy": JobSpyAdapter,
}

# which sources are ATS crawlers (driven by the company registry)
ATS_SOURCES = ("greenhouse", "lever", "ashby", "smartrecruiters")

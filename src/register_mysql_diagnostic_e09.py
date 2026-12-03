"""Publish or verify the sealed E09 diagnostic group."""
from audit_mysql_e09_isolation import audit_isolation
from mysql_diagnostic_publication import DiagnosticGroup, publish_group
from prepare_mysql_e09_events import DESIGN, SOURCE, VERSION, build_events
from storage import ROOT
from verify_mysql_e09_evidence import verify_events


OUT = ROOT / "results/mysql_diagnostic_e09_v1"


def publish(store=None):
    group = DiagnosticGroup(version=VERSION, source=SOURCE, family="E09", attack_class="exfiltration", design=DESIGN,
                            output=OUT, entrypoint="register_mysql_diagnostic_e09.py",
                            code_files=("prepare_mysql_e09_events.py", "verify_mysql_e09_evidence.py",
                                        "audit_mysql_e09_isolation.py", "audit_mysql_p10_isolation.py",
                                        "mysql_diagnostic_publication.py"))
    return publish_group(group, build_events(), verify_events, audit_isolation, store)


if __name__ == "__main__":
    result = publish()
    print(result["status"], result["admitted"])

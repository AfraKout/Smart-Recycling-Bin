"""Attend les API locales avant d’ouvrir Streamlit."""

import argparse
from math import isfinite
from time import monotonic, sleep

from requests import RequestException

from .inference import SERVICES, check_health


def wait_for_services(services, timeout=60):
    deadline = monotonic() + timeout
    announced = set()
    while True:
        errors = {}
        for name, url in services.items():
            try:
                mode = check_health(name, url)
            except (RequestException, ValueError) as error:
                errors[name] = str(error)
                continue
            if name not in announced:
                detail = "modèle chargé" if mode == "model" else "mode fictif · vérifier le chemin de model.pth"
                print(f"{name} ({url}) — {detail}", flush=True)
                announced.add(name)
        if not errors:
            return True
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        sleep(min(1, remaining))

    for name, error in errors.items():
        print(f"{name} indisponible sur {services[name]} — {error}", flush=True)
    print("Vérifiez les journaux des services avant de relancer Streamlit.", flush=True)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=60, help="Délai de démarrage en secondes")
    args = parser.parse_args()
    if not isfinite(args.timeout) or args.timeout < 0:
        parser.error("--timeout doit être positif ou nul.")
    print("Vérification des services d’inférence…", flush=True)
    return 0 if wait_for_services(SERVICES, args.timeout) else 1


if __name__ == "__main__":
    raise SystemExit(main())

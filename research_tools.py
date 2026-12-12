
def list_countries(collection):

    data = collection.get(
        include=["metadatas"]
    )

    countries = set()

    for meta in data["metadatas"]:
        countries.add(meta["country"])

    return sorted(countries)


def check_coverage(evidence, countries):

    coverage = {}

    for country in countries:

        sources = {
            item["source"]
            for item in evidence
            if item["country"] == country
        }

        coverage[country] = {
            "source_count": len(sources),
            "sources": sorted(sources),
            "has_evidence": len(sources) > 0
        }

    return coverage

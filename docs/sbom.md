# SBOM and provenance for published images

The `container-publish` workflow records a Software Bill of Materials (SBOM) and full
provenance for every image it publishes, for both `linux/amd64` and `linux/arm64`.

## Fetching them by digest

```
docker buildx imagetools inspect ghcr.io/qfunction-ai/letta-local@sha256:<digest> --format '{{ json .SBOM }}'
docker buildx imagetools inspect ghcr.io/qfunction-ai/letta-local@sha256:<digest> --format '{{ json .Provenance }}'
```

The publish job fails closed if either attestation is missing for either platform.

## The `unknown/unknown` entries

`docker buildx imagetools inspect` (and the registry UI) show two extra entries per image,
`unknown/unknown` for both architectures. Those are the attestation manifests — the SBOM and
the provenance — not runnable images. Deleting them removes the attestations.

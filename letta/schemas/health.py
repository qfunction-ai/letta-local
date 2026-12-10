from pydantic import BaseModel


class Health(BaseModel):
    """
    The public health body. Coarse booleans only (v0.16.44): the
    sandbox/audit detail moved to GET /v1/admin/posture (admin
    credential) — see the consumer notice. `sandbox_enforced` is the
    derived signal that tools run isolated: an isolating executor
    (Landlock, e2b or modal) with neither the unsandboxed nor the
    reduced-isolation opt-in active. The kernel's network-rules support
    does not factor in — on kernels without it, network tools fail
    closed and filesystem isolation still holds.
    """

    version: str
    status: str
    secure_mode: bool = False
    encryption: bool = False
    sandbox_enforced: bool = False

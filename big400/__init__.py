"""BIG400 bottle inspection - edge runtime (v2).

    big400.orchestrator   Modbus TCP server towards the PLC, cycle state machine
    big400.vision         cameras + inference + S3 upload, one process, one thread per station

Start them with `python -m big400.orchestrator` and `python -m big400.vision`.
"""
__version__ = "2.0.0"

from observability.tracing import setup_tracing

print("1. script started")

provider = setup_tracing()

print("2. tracing setup finished")

tracer = provider.get_tracer(__name__)

print("3. tracer created")

with tracer.start_as_current_span(
    "phoenix.smoke_test"
) as span:

    print("4. inside span")

    span.set_attribute(
        "test.message",
        "hello phoenix",
    )

print("5. span finished")

provider.force_flush()

print("6. force flush finished")
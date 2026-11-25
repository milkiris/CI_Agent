
import httpx
import pytest
import respx

from clients.github_client import GitHubClient
from errors.github import GitHubAuthError, GitHubNotFoundError
from models.github import WorkflowRun

@pytest.mark.asyncio
@respx.mock
async def test_get_workflow_run():

    respx.get(
        "https://api.github.com/repos/o/r/actions/runs/123"
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "id": 123,
                "name": "CI",
                "event": "push",
                "status": "completed",
                "conclusion": "failure",
                "head_sha": "abc123",
                "run_attempt": 1,
            },
        )
    )

    async with GitHubClient(token="test") as client:
        run = await client.get_workflow_run(
            "o", "r", 123
        )

    assert run.id == 123
    assert run.conclusion == "failure"
    assert run.run_attempt == 1
    assert isinstance(run, WorkflowRun)



@pytest.mark.asyncio
@respx.mock
async def test_unauthorized_no_retry():

    route = respx.get(
        "https://api.github.com/repos/o/r/actions/runs/123"
    ).mock(
        return_value=httpx.Response(401)
    )

    async with GitHubClient(
        token="invalid",
        max_retries=2,
    ) as client:

        with pytest.raises(GitHubAuthError):
            await client.get_workflow_run(
                "o", "r", 123
            )

    assert route.call_count == 1



@pytest.mark.asyncio
@respx.mock
async def test_list_jobs_pagination():

    url = (
        "https://api.github.com"
        "/repos/o/r/actions/runs/123/jobs"
    )

    first_page = [
        {
            "id": i,
            "run_id": 123,
            "name": f"job-{i}",
            "status": "completed",
            "conclusion": "success",
            "steps": [],
        }
        for i in range(100)
    ]

    second_page = [
        {
            "id": 100,
            "run_id": 123,
            "name": "job-100",
            "status": "completed",
            "conclusion": "failure",
            "steps": [],
        }
    ]

    respx.get(url, params={
        "per_page": 100,
        "page": 1,
        "filter": "latest",
    }).mock(
        return_value=httpx.Response(
            200, json={"jobs": first_page}
        )
    )

    respx.get(url, params={
        "per_page": 100,
        "page": 2,
        "filter": "latest",
    }).mock(
        return_value=httpx.Response(
            200, json={"jobs": second_page}
        )
    )

    async with GitHubClient(token="test") as client:
        jobs = await client.list_workflow_jobs(
            "o", "r", 123
        )

    assert len(jobs) == 101
    assert jobs[-1].conclusion == "failure"
    

@pytest.mark.asyncio
@respx.mock
async def test_not_found_no_retry():

    route = respx.get(
        "https://api.github.com/repos/o/r/actions/runs/123"
    ).mock(
        return_value=httpx.Response(404)
    )

    async with GitHubClient(
        token="test",
        max_retries=2,
    ) as client:

        with pytest.raises(GitHubNotFoundError):
            await client.get_workflow_run(
                "o", "r", 123
            )

    assert route.call_count == 1

@pytest.mark.asyncio
@respx.mock
async def test_server_error_retry(monkeypatch):

    async def no_sleep(delay):
        pass

    monkeypatch.setattr(
        "clients.github_client.asyncio.sleep",
        no_sleep,
    )

    route = respx.get(
        "https://api.github.com/repos/o/r/actions/runs/123"
    ).mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(503),
            httpx.Response(200, json={
                "id": 123,
                "event": "push",
                "status": "completed",
                "head_sha": "abc123",
            }),
        ]
    )

    async with GitHubClient(
        token="test",
        max_retries=2,
    ) as client:

        run = await client.get_workflow_run(
            "o", "r", 123
        )

    assert run.id == 123
    assert route.call_count == 3
    
    



@pytest.mark.asyncio
@respx.mock
@pytest.mark.parametrize("download", [False, True])
async def test_transport_failure_distinct_from_response(download):
    from errors.github import GitHubTransportError
    api = "https://api.github.com/repos/o/r/actions/jobs/1/logs"
    url = "https://logs.example.test/log"
    if download:
        respx.get(api).respond(302, headers={"Location": url})
    else:
        url = api
    respx.get(url).mock(side_effect=httpx.ConnectError("connection failed"))
    async with GitHubClient(token="test", max_retries=0) as client:
        with pytest.raises(GitHubTransportError):
            await client.get_job_logs("o", "r", 1)


@pytest.mark.asyncio
@respx.mock
async def test_malformed_json_remains_response_error():
    from errors.github import GitHubResponseError
    respx.get("https://api.github.com/repos/o/r/actions/runs/123").respond(200, text="bad json")
    async with GitHubClient(token="test", max_retries=0) as client:
        with pytest.raises(GitHubResponseError):
            await client.get_workflow_run("o", "r", 123)

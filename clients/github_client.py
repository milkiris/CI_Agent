# clients/github_client.py
# 核心工具
import asyncio
import random
from urllib.parse import quote, urlparse

import httpx
from pydantic import ValidationError
import time

from models.github import (
    WorkflowRun,
    WorkflowJob,
    JobLogs,
    ChangedFile,
    CommitDiff,
)
from errors.github import (
    GitHubAuthError,
    GitHubPermissionError,
    GitHubNotFoundError,
    GitHubRateLimitError,
    GitHubServerError,
    GitHubTimeoutError,
    GitHubResponseError,
    GitHubTransportError,
)


class GitHubClient:

    BASE_URL = "https://api.github.com"

    def __init__(
        self,
        token: str | None = None,
        timeout: float = 15.0,
        max_retries: int = 2, # max attempt =
        max_log_bytes: int = 2_000_000,
    ):
        self.max_retries = max_retries
        self.max_log_bytes = max_log_bytes

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

        if token:
            headers["Authorization"] = f"Bearer {token}"

        self.http = httpx.AsyncClient(   #发起异步请求。
            base_url=self.BASE_URL,
            headers=headers,
            timeout=timeout,
            follow_redirects=False,  # 表示客户端不会自动跟随 HTTP 重定向
        )

    async def __aenter__(self):
        return self

    async def __aexit__(
        self, exc_type, exc_value, traceback
    ):
        await self.http.aclose()

    async def _request(self, 
                       path: str, 
                       params=None, 
                       expected_status: int | None = None,
                       allow_redirect: bool = False,):
        
        start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                response = await self.http.get(
                    path, 
                    params=params,
                    follow_redirects=False,
                )
                
                if allow_redirect and response.status_code == 302:
                    return response
                
                # response.raise_for_status()
                
                # 网络异常
                if response.status_code == 401:
                    raise GitHubAuthError(
                        "Invalid GitHub credentials"
                    )

                if response.status_code == 404:
                    raise GitHubNotFoundError(path)

                if response.status_code in (403, 429):
                    remaining = response.headers.get(
                        "x-ratelimit-remaining"
                    )

                    is_limited = (
                        response.status_code == 429
                        or remaining == "0"
                        or "retry-after" in response.headers
                        or "secondary rate limit"
                        in response.text.lower()
                    )

                    if is_limited:
                        if attempt == self.max_retries:
                            raise GitHubRateLimitError(path)

                        retry_after = response.headers.get(
                            "retry-after"
                        )
                        if retry_after:
                            try:
                                delay = min(
                                    max(float(retry_after), 0),
                                    60,
                                )
                            except ValueError:
                                delay = 2 ** attempt
                        else:
                            delay = min(
                                2 ** attempt + random.random(),
                                60,
                            )
                            
                        
                        max_retry_wait = 30.0
                        elapsed = time.perf_counter() - start

                        remaining = max_retry_wait - elapsed

                        if remaining <= 0 or delay > remaining:
                            raise GitHubRateLimitError(
                                "Retry time budget exceeded"
                            )

                        await asyncio.sleep(delay)
                        continue

                    raise GitHubPermissionError(path)

                if response.status_code >= 500:
                    if attempt == self.max_retries:
                        raise GitHubServerError(path)

                    await asyncio.sleep(2 ** attempt)
                    continue

                if expected_status is not None:
                    if response.status_code != expected_status:
                        raise GitHubResponseError(
                            f"Expected HTTP {expected_status}, "
                            f"got {response.status_code}"
                        )
                else:
                    response.raise_for_status()
                
                return response

            # http响应错误
            
            except httpx.TimeoutException as exc:
                # 网络很慢，规定的超时时间内没有完成请求
                if attempt == self.max_retries:
                    raise GitHubTimeoutError(path) from exc

                await asyncio.sleep(2 ** attempt)

            except httpx.RequestError as exc:
                # DNS 解析失败、网络连接失败、网络传输中断
                if attempt == self.max_retries:
                    raise GitHubTransportError(
                        f"Network error: {path}"
                    ) from exc

                await asyncio.sleep(2 ** attempt)

            except httpx.HTTPStatusError as exc:
                # 如果状态码不符合预期，就会抛出 HTTP 状态异常。
                raise GitHubResponseError(
                    f"HTTP {exc.response.status_code}: "
                    f"{path}"
                ) from exc

        raise GitHubResponseError("Retries exhausted")

    async def _get_json(self, path: str, params=None):
        # 解析 JSON
        response = await self._request(path, params)

        try:
            return response.json()
        except ValueError as exc:
            raise GitHubResponseError(
                f"Invalid JSON from {path}"
            ) from exc
    
    async def get_workflow_run(
        self,
        owner: str,
        repo: str,
        run_id: int,
    ) -> WorkflowRun:

        path = (
            f"/repos/{owner}/{repo}"
            f"/actions/runs/{run_id}"
        )

        data = await self._get_json(path)

        try:
            return WorkflowRun.model_validate(data)
        except ValidationError as exc:
            raise GitHubResponseError(
                "Invalid workflow response"
            ) from exc


    async def list_workflow_jobs(
        self,
        owner: str,
        repo: str,
        run_id: int,
        run_attempt: int | None = None,
    ) -> list[WorkflowJob]:

        if run_attempt is None:
            path = (
                f"/repos/{owner}/{repo}"
                f"/actions/runs/{run_id}/jobs"
            )
            params = {"filter": "latest"}
        else:
            path = (
                f"/repos/{owner}/{repo}"
                f"/actions/runs/{run_id}"
                f"/attempts/{run_attempt}/jobs"
            )
            params = {}

        jobs = []
        page = 1

        while True:
            data = await self._get_json(
                path,
                params={
                    **params,
                    "per_page": 100,
                    "page": page,
                },
            )

            raw_jobs = data["jobs"]

            for raw_job in raw_jobs:
                try:
                    jobs.append(
                        WorkflowJob.model_validate({
                            **raw_job,
                            "run_id": run_id,
                        })
                    )
                except ValidationError as exc:
                    raise GitHubResponseError(
                        "Invalid workflow job"
                    ) from exc

            if len(raw_jobs) < 100:
                break

            page += 1

        return jobs
    
    async def get_job_logs(
        self,
        owner: str,
        repo: str,
        job_id: int,
    ) -> JobLogs:

        path = (
            f"/repos/{owner}/{repo}"
            f"/actions/jobs/{job_id}/logs"
        )

        response = await self._request(path, allow_redirect=True)

        if response.status_code != 302: 
            # 302 临时重定向
            raise GitHubResponseError(
                "Expected 302 for job logs"
            )

        download_url = response.headers.get("Location")

        if not download_url:
            raise GitHubResponseError(
                "Missing log download URL"
            )

        parsed = urlparse(download_url)
        # urlparse() 会把 URL 拆成不同部分。
        # 比如 "https://example.com/logs/job123.txt"
        # parsed.scheme    # "https"
        # parsed.hostname  # "example.com"
        # parsed.path      # "/logs/job123.txt"

        if parsed.scheme != "https" or not parsed.hostname:
            raise GitHubResponseError(
                "Invalid log download URL"
            )

        # Redirect destination is untrusted.
        # Never forward the GitHub API token.
        chunks = []    # 保存已接收的日志数据块。
        total_bytes = 0   # 记录已保存多少字节。
        truncated = False   # 记录日志是否被截断。

        try:
            # 创建另一个没有 GitHub Authorization Header 的客户端
            # 临时下载 URL 本身可能就是一种具有访问权限的签名 URL。
            # 即使不传 GitHub Token，也不能把这个 URL 随意记录到公开日志或发送给 LLM。
            async with httpx.AsyncClient(
                timeout=30.0,
                follow_redirects=False,
            ) as downloader:
                async with downloader.stream(
                    "GET", download_url
                ) as log_response:

                    log_response.raise_for_status()

                    async for chunk in log_response.aiter_bytes():   # 流式下载，可以逐块读取
                        remaining = (
                            self.max_log_bytes - total_bytes
                        )

                        if len(chunk) > remaining:
                            chunks.append(chunk[:remaining])
                            truncated = True
                            break

                        chunks.append(chunk)
                        total_bytes += len(chunk)

        except httpx.TimeoutException as exc:
            raise GitHubTimeoutError(
                "Job log download timed out"
            ) from exc
        except httpx.RequestError as exc:
            raise GitHubTransportError("Job log download transport failed") from exc
        except httpx.HTTPError as exc:
            raise GitHubResponseError(
                "Job log download failed"
            ) from exc

        # bytes 转换成 str，给Agent使用的日志文本
        content = b"".join(chunks).decode(
            "utf-8", errors="replace"
        )

        return JobLogs(
            job_id=job_id,
            content=content,
            truncated=truncated,
        )
        
    async def get_commit_diff(
        self,
        owner: str,
        repo: str,
        base_sha: str,
        head_sha: str,
    ) -> CommitDiff:

        base = quote(base_sha, safe="")
        head = quote(head_sha, safe="")

        path = (
            f"/repos/{owner}/{repo}"
            f"/compare/{base}...{head}"  # 这里的...是比较语法
        )

        data = await self._get_json(
            path,
            params={"per_page": 100, "page": 1},
        )

        try:
            files = [
                ChangedFile.model_validate(item)
                for item in data["files"]
            ]
        except (KeyError, TypeError, ValidationError) as exc:
            # KeyError 响应中没有 files 字段
            # TypeError files 不是可迭代对象等情况
            # ValidationError 文件数据不符合 ChangedFile 定义
            raise GitHubResponseError(
                "Invalid commit comparison response"
            ) from exc

        return CommitDiff(
            base_sha=base_sha,
            head_sha=head_sha,
            files=files,
            additions=sum(f.additions for f in files),
            deletions=sum(f.deletions for f in files),
        )

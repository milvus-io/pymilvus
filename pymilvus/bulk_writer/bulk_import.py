# Copyright (C) 2019-2023 Zilliz. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
# in compliance with the License. You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software distributed under the License
# is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
# or implied. See the License for the specific language governing permissions and limitations under
# the License.

import json
import logging
from typing import Dict, List, Optional, Union

import requests

from pymilvus.exceptions import MilvusException

logger = logging.getLogger(__name__)


def _http_headers(api_key: str, db_name: str = "", headers: Optional[Dict[str, str]] = None):
    result = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_7_0) AppleWebKit/535.11 (KHTML, like Gecko) "
        "Chrome/17.0.963.56 Safari/535.11",
        "Accept": "application/json",
        "Accept-Encodin": "gzip,deflate,sdch",
        "Accept-Languag": "en-US,en;q=0.5",
        "Authorization": f"Bearer {api_key}",
    }
    if db_name:
        result["DB-Name"] = db_name
    if headers:
        result.update(headers)
    return result


def _throw(msg: str):
    logger.error(msg)
    raise MilvusException(message=msg)


def _handle_response(url: str, res: json):
    inner_code = res["code"]
    if inner_code != 0:
        inner_message = res["message"]
        _throw(f"Failed to request url: {url}, code: {inner_code}, message: {inner_message}")


def _post_request(
    url: str,
    api_key: str,
    params: {},
    timeout: int = 20,
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    **kwargs,
) -> requests.Response:
    """Send a POST request with 1-way / 2-way optional certificate validation

    Args:
        url (str): The endpoint URL
        api_key (str): API key for authentication
        params (dict): JSON parameters for the request
        timeout (int): Timeout for the request
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.

    Returns:
        requests.Response: Response object.
    """
    db_name = kwargs.pop("db_name", "")
    headers = kwargs.pop("headers", None)
    try:
        resp = requests.post(
            url=url,
            headers=_http_headers(api_key, db_name, headers),
            json=params,
            timeout=timeout,
            verify=verify,
            cert=cert,
            **kwargs,
        )
        if resp.status_code != 200:
            _throw(f"Failed to post url: {url}, status code: {resp.status_code}")
        else:
            return resp
    except Exception as err:
        _throw(f"Failed to post url: {url}, error: {err}")


def _get_request(
    url: str, api_key: str, params: {}, timeout: int = 20, **kwargs
) -> requests.Response:
    try:
        resp = requests.get(
            url=url, headers=_http_headers(api_key), params=params, timeout=timeout, **kwargs
        )
        if resp.status_code != 200:
            _throw(f"Failed to get url: {url}, status code: {resp.status_code}")
        else:
            return resp
    except Exception as err:
        _throw(f"Failed to get url: {url}, error: {err}")


## bulkinsert RESTful api wrapper
def bulk_import(
    url: str,
    collection_name: str,
    db_name: str = "",
    files: Optional[List[List[str]]] = None,
    object_url: str = "",
    object_urls: Optional[List[List[str]]] = None,
    cluster_id: str = "",
    project_id: str = "",
    region_id: str = "",
    api_key: str = "",
    access_key: str = "",
    secret_key: str = "",
    token: str = "",
    volume_name: str = "",
    data_paths: [List[List[str]]] = None,
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
) -> requests.Response:
    """call bulkinsert restful interface to import files

    Args:
        url (str): url of the server
        collection_name (str): name of the target collection
        db_name (str): name of target database
        partition_name (str): name of the target partition
        files (list of list of str): The files that contain the data to import.
             A sub-list contains a single JSON or Parquet file, or a set of Numpy files.
        api_key (str): API key to authenticate your requests

        cluster_id (str): Zilliz Cloud only. ID of a Milvus instance.
        project_id (str): Zilliz Cloud only. ID of a project, for project databases.
        region_id (str): Zilliz Cloud only. ID of a region, for project databases.
        object_url (str): Zilliz Cloud only. Deprecated object URL of the object to import;
             use `object_urls` instead.
        object_urls (list of list of str): Zilliz Cloud only. Object URLs that contain the
             data to import. A sub-list contains a single object URL.
        access_key (str): Zilliz Cloud only. Access key to access the object storage.
        secret_key (str): Zilliz Cloud only. Secret key to access the object storage.
        token (str): Zilliz Cloud only. Access token to access the object storage.

        volume_name (str): Zilliz Cloud only. Name of the volume to import.
        data_paths (list of list of str): Zilliz Cloud only. Paths of files that contain
             the data to import.
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.
        headers (dict, optional): Extra HTTP headers merged into the request; a
             caller's value overrides the SDK default for the same name. For example,
             ``{IDEMPOTENCY_KEY_HEADER: "nightly-batch-3"}`` makes a retry with the same key
             resolve to the original import job instead of creating a second one
             (at most 256 bytes of printable ASCII, else error 1100; see the Milvus
             idempotent requests guide).

    Returns:
        response of the restful interface

    Examples:
        >>> # 1. Import multiple files into an open-source Milvus instance
        >>> bulk_import(
        ...    url="http://127.0.0.1:19530",
        ...    api_key="username:password",
        ...    db_name="",
        ...    collection_name="my_collection",
        ...    partition_name="", # If Collection not enable partitionKey, can be specified.
        ...    files=[
        ...        ["parquet-folder/1.parquet"],
        ...        ["parquet-folder-2/1.parquet"]
        ...    ]
        ... )

        >>> # 2. Import multiple files or folders from object storage into a Zilliz Cloud instance
        >>> bulk_import(
        ...    url="https://api.cloud.zilliz.com", # If regions in China, it is: https://api.cloud.zilliz.com.cn
        ...    api_key="YOUR_API_KEY",
        ...    cluster_id="in0x-xxx",
        ...    db_name="", # Only For Dedicated deployments: this parameter can be specified.
        ...    collection_name="my_collection",
        ...    partition_name="", # If Collection not enable partitionKey, can be specified.
        ...    object_urls=[
        ...        ["s3://bucket-name/parquet-folder-1/1.parquet"],
        ...        ["s3://bucket-name/parquet-folder-2/1.parquet"],
        ...        ["s3://bucket-name/parquet-folder-3/"]
        ...    ],
        ...    access_key="your-access-key",
        ...    secret_key="your-secret-key",
        ...    token="your-token" # for short-term credentials, also include `token`
        ... )

        >>> # 3. Import multiple files or folders from a Zilliz Volume into a Zilliz Cloud instance
        >>> bulk_import(
        ...     url="https://api.cloud.zilliz.com", # If regions in China, it is: https://api.cloud.zilliz.com.cn
        ...     api_key="YOUR_API_KEY",
        ...     cluster_id="in0x-xxx",
        ...     db_name="", # Only For Dedicated deployments: this parameter can be specified.
        ...     collection_name="my_collection",
        ...     partition_name="", # If Collection not enable partitionKey, can be specified.
        ...     volume_name="my_volume",
        ...     data_paths=[
        ...         ["parquet-folder/1.parquet"],
        ...         ["parquet-folder-2/"]
        ...     ]
        ... )

        >>> # 4. Import multiple files or folders into a Zilliz Cloud project database
        >>> bulk_import(
        ...     url="https://api.cloud.zilliz.com", # If regions in China, it is: https://api.cloud.zilliz.com.cn
        ...     api_key="YOUR_API_KEY",
        ...     project_id="proj-xxx",
        ...     region_id="aws-us-west-2",
        ...     collection_name="my_collection",
        ...     partition_name="", # If Collection not enable partitionKey, can be specified.
        ...     object_urls=[
        ...         ["s3://bucket-name/parquet-folder-1/1.parquet"],
        ...         ["s3://bucket-name/parquet-folder-2/1.parquet"],
        ...         ["s3://bucket-name/parquet-folder-3/"]
        ...     ],
        ...     access_key="your-access-key",
        ...     secret_key="your-secret-key",
        ...     token="your-token" # for short-term credentials, also include `token`
        ... )

        >>> # 5. Make an import retry-safe with an idempotency key (Milvus with
        >>> #    idempotent bulk import). Reuse the same key when retrying one logical
        >>> #    request; a retry then resolves to the original job instead of
        >>> #    creating a second one. Use a new key for a new request.
        >>> from pymilvus.bulk_writer import IDEMPOTENCY_KEY_HEADER
        >>> bulk_import(
        ...    url="http://127.0.0.1:19530",
        ...    api_key="username:password",
        ...    collection_name="my_collection",
        ...    files=[["parquet-folder/1.parquet"]],
        ...    headers={IDEMPOTENCY_KEY_HEADER: "nightly-2026-09-07-batch-3"},
        ... )
    """
    request_url = url + "/v2/vectordb/jobs/import/create"

    partition_name = kwargs.pop("partition_name", "")
    params = {
        "collectionName": collection_name,
        "dbName": db_name,
        "partitionName": partition_name,
        "files": files,
        "objectUrl": object_url,
        "objectUrls": object_urls,
        "clusterId": cluster_id,
        "projectId": project_id,
        "regionId": region_id,
        "accessKey": access_key,
        "secretKey": secret_key,
        "token": token,
        "volumeName": volume_name,
        "dataPaths": data_paths,
    }

    options = kwargs.pop("options", {})
    if isinstance(options, dict):
        params["options"] = options

    resp = _post_request(
        url=request_url,
        api_key=api_key,
        params=params,
        verify=verify,
        cert=cert,
        db_name=db_name,
        headers=headers,
        **kwargs,
    )
    _handle_response(request_url, resp.json())
    return resp


def get_import_progress(
    url: str,
    job_id: str,
    cluster_id: str = "",
    project_id: str = "",
    region_id: str = "",
    api_key: str = "",
    db_name: str = "",
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
) -> requests.Response:
    """get job progress

    Args:
        url (str): url of the server
        job_id (str): a job id
        cluster_id (str): Zilliz Cloud only. ID of a Milvus instance.
        project_id (str): Zilliz Cloud only. ID of a project, for project databases.
        region_id (str): Zilliz Cloud only. ID of a region, for project databases.
        api_key (str): API key to authenticate your requests.
        db_name (str): database name, sent via DB-Name header for RBAC
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.
        headers (dict, optional): Extra HTTP headers merged into the request; a
             caller's value overrides the SDK default for the same name.

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/vectordb/jobs/import/describe"

    params = {
        "jobId": job_id,
        "clusterId": cluster_id,
        "projectId": project_id,
        "regionId": region_id,
    }

    resp = _post_request(
        url=request_url,
        api_key=api_key,
        params=params,
        verify=verify,
        cert=cert,
        db_name=db_name,
        headers=headers,
        **kwargs,
    )
    _handle_response(request_url, resp.json())
    return resp


def commit_import(
    url: str,
    job_id: str,
    cluster_id: str = "",
    project_id: str = "",
    region_id: str = "",
    api_key: str = "",
    db_name: str = "",
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
) -> requests.Response:
    """commit an import job (2PC). Makes imported data visible.

    Args:
        url (str): url of the server
        job_id (str): a job id
        cluster_id (str): Zilliz Cloud only. ID of a Milvus instance.
        project_id (str): Zilliz Cloud only. ID of a project, for project databases.
        region_id (str): Zilliz Cloud only. ID of a region, for project databases.
        api_key (str): API key to authenticate your requests.
        db_name (str): database name, sent via DB-Name header for RBAC
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.
        headers (dict, optional): Extra HTTP headers merged into the request; a
             caller's value overrides the SDK default for the same name.

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/vectordb/jobs/import/commit"

    params = {
        "jobId": job_id,
        "clusterId": cluster_id,
        "projectId": project_id,
        "regionId": region_id,
    }

    resp = _post_request(
        url=request_url,
        api_key=api_key,
        params=params,
        verify=verify,
        cert=cert,
        db_name=db_name,
        headers=headers,
        **kwargs,
    )
    _handle_response(request_url, resp.json())
    return resp


def abort_import(
    url: str,
    job_id: str,
    cluster_id: str = "",
    project_id: str = "",
    region_id: str = "",
    api_key: str = "",
    db_name: str = "",
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
) -> requests.Response:
    """abort an import job (2PC). Discards the imported data.

    Args:
        url (str): url of the server
        job_id (str): a job id
        cluster_id (str): Zilliz Cloud only. ID of a Milvus instance.
        project_id (str): Zilliz Cloud only. ID of a project, for project databases.
        region_id (str): Zilliz Cloud only. ID of a region, for project databases.
        api_key (str): API key to authenticate your requests.
        db_name (str): database name, sent via DB-Name header for RBAC
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.
        headers (dict, optional): Extra HTTP headers merged into the request; a
             caller's value overrides the SDK default for the same name.

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/vectordb/jobs/import/abort"

    params = {
        "jobId": job_id,
        "clusterId": cluster_id,
        "projectId": project_id,
        "regionId": region_id,
    }

    resp = _post_request(
        url=request_url,
        api_key=api_key,
        params=params,
        verify=verify,
        cert=cert,
        db_name=db_name,
        headers=headers,
        **kwargs,
    )
    _handle_response(request_url, resp.json())
    return resp


def list_import_jobs(
    url: str,
    collection_name: str = "",
    db_name: str = "",
    cluster_id: str = "",
    project_id: str = "",
    region_id: str = "",
    api_key: str = "",
    page_size: int = 10,
    current_page: int = 1,
    verify: Optional[Union[bool, str]] = True,
    cert: Optional[Union[str, tuple]] = None,
    headers: Optional[Dict[str, str]] = None,
    **kwargs,
) -> requests.Response:
    """list jobs in a cluster

    Args:
        url (str): url of the server
        collection_name (str): name of the target collection
        cluster_id (str): Zilliz Cloud only. ID of a Milvus instance.
        project_id (str): Zilliz Cloud only. ID of a project, for project databases.
        region_id (str): Zilliz Cloud only. ID of a region, for project databases.
        api_key (str): API key to authenticate your requests.
        page_size (int): pagination size
        current_page (int): pagination
        verify (bool, str, optional): Either a boolean, to verify the server's TLS certificate
             or a string, which must be server's certificate path. Defaults to `True`.
        cert (str, tuple, optional): if String, path to ssl client cert file.
                                     if Tuple, ('cert', 'key') pair.
        headers (dict, optional): Extra HTTP headers merged into the request; a
             caller's value overrides the SDK default for the same name.

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/vectordb/jobs/import/list"

    params = {
        "collectionName": collection_name,
        "dbName": db_name,
        "clusterId": cluster_id,
        "projectId": project_id,
        "regionId": region_id,
        "pageSize": page_size,
        "currentPage": current_page,
    }

    resp = _post_request(
        url=request_url,
        api_key=api_key,
        params=params,
        verify=verify,
        cert=cert,
        db_name=db_name,
        headers=headers,
        **kwargs,
    )
    _handle_response(request_url, resp.json())
    return resp

"""Zilliz Cloud volume RESTful API wrappers.

Zilliz Cloud only.
"""

import json
import logging
from typing import Optional

import requests

from pymilvus.exceptions import MilvusException

logger = logging.getLogger(__name__)


def list_volumes(
    url: str,
    api_key: str,
    project_id: str,
    current_page: int = 1,
    page_size: int = 10,
    volume_type: Optional[str] = None,
    **kwargs,
) -> requests.Response:
    """call listVolumes restful interface to list volumes of project

    Args:
        url (str): url of the server
        api_key (str): API key to authenticate your requests.
        project_id (str): the id of project
        current_page (int): the current page
        page_size (int): the size of each page
        volume_type (str): filter by volume type, available values: MANAGED or EXTERNAL

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/volumes"

    params = {"projectId": project_id, "currentPage": current_page, "pageSize": page_size}
    if volume_type is not None:
        params["type"] = volume_type

    resp = _get_request(url=request_url, api_key=api_key, params=params, **kwargs)
    _handle_response(request_url, resp.json())
    return resp


def create_volume(
    url: str,
    api_key: str,
    project_id: str,
    region_id: str,
    volume_name: str,
    volume_type: Optional[str] = None,
    storage_integration_id: Optional[str] = None,
    path: Optional[str] = None,
    **kwargs,
) -> requests.Response:
    """call createVolume restful interface to create new volume

    Args:
        url (str): url of the server
        api_key (str): API key to authenticate your requests.
        project_id (str): id of the project
        region_id (str): id of the region
        volume_name (str): name of the volume
        volume_type (str): volume type, available values:
            MANAGED or EXTERNAL. Defaults to MANAGED when not set.
        storage_integration_id (str): Storage Integration ID,
            required for EXTERNAL type
        path (str): storage path for EXTERNAL type.
            If not set, defaults to the storage integration root directory.
            If set, the path must end with '/'.

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/volumes/create"

    params = {
        "projectId": project_id,
        "regionId": region_id,
        "volumeName": volume_name,
    }
    if volume_type is not None:
        params["type"] = volume_type
    if storage_integration_id is not None:
        params["storageIntegrationId"] = storage_integration_id
    if path is not None:
        params["path"] = path

    resp = _post_request(url=request_url, api_key=api_key, params=params, **kwargs)
    _handle_response(request_url, resp.json())
    return resp


def delete_volume(
    url: str,
    api_key: str,
    volume_name: str,
    **kwargs,
) -> requests.Response:
    """call deleteVolume restful interface to delete volume

    Args:
        url (str): url of the server
        api_key (str): API key to authenticate your requests.
        volume_name (str): name of the volume

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/volumes/" + volume_name

    resp = _delete_request(url=request_url, api_key=api_key, **kwargs)
    _handle_response(request_url, resp.json())
    return resp


def describe_volume(
    url: str,
    api_key: str,
    volume_name: str,
    **kwargs,
) -> requests.Response:
    """call describeVolume restful interface to get volume details

    Args:
        url (str): url of the server
        api_key (str): API key to authenticate your requests.
        volume_name (str): name of the volume

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/volumes/" + volume_name

    resp = _get_request(url=request_url, api_key=api_key, params={}, **kwargs)
    _handle_response(request_url, resp.json())
    return resp


def apply_volume(
    url: str,
    api_key: str,
    volume_name: str,
    path: str,
    **kwargs,
) -> requests.Response:
    """call applyVolume restful interface to apply cred of volume

    Args:
        url (str): url of the server
        api_key (str): API key to authenticate your requests.
        volume_name (str): name of the volume
        path(str): path of the volume

    Returns:
        response of the restful interface
    """
    request_url = url + "/v2/volumes/apply"

    params = {"volumeName": volume_name, "path": path}

    resp = _post_request(url=request_url, api_key=api_key, params=params, **kwargs)
    _handle_response(request_url, resp.json())
    return resp


def _http_headers(api_key: str):
    return {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_7_0) AppleWebKit/535.11 (KHTML, like Gecko) "
        "Chrome/17.0.963.56 Safari/535.11",
        "Accept": "application/json",
        "Accept-Encodin": "gzip,deflate,sdch",
        "Accept-Languag": "en-US,en;q=0.5",
        "Authorization": f"Bearer {api_key}",
    }


def _throw(msg: str):
    logger.error(msg)
    raise MilvusException(message=msg)


def _handle_response(url: str, res: json):
    inner_code = res["code"]
    if inner_code != 0:
        inner_message = res["message"]
        _throw(f"Failed to request url: {url}, code: {inner_code}, message: {inner_message}")


def _get_request(
    url: str,
    api_key: str,
    params: {},
    timeout: int = 60,
    **kwargs,
) -> requests.Response:
    """Send a GET request

    Args:
        url (str): The endpoint URL
        api_key (str): API key for authentication
        params (dict): JSON parameters for the request
        timeout (int): Timeout for the request

    Returns:
        requests.Response: Response object.
    """
    try:
        resp = requests.get(
            url=url,
            headers=_http_headers(api_key),
            params=params,
            timeout=timeout,
            **kwargs,
        )
        if resp.status_code != 200:
            _throw(f"Failed to get url: {url}, status code: {resp.status_code}")
        else:
            return resp
    except Exception as err:
        _throw(f"Failed to get url: {url}, error: {err}")


def _post_request(
    url: str,
    api_key: str,
    params: {},
    timeout: int = 60,
    **kwargs,
) -> requests.Response:
    """Send a POST request

    Args:
        url (str): The endpoint URL
        api_key (str): API key for authentication
        params (dict): JSON parameters for the request
        timeout (int): Timeout for the request

    Returns:
        requests.Response: Response object.
    """
    try:
        resp = requests.post(
            url=url,
            headers=_http_headers(api_key),
            json=params,
            timeout=timeout,
            **kwargs,
        )
    except Exception as err:
        msg = f"Failed to post url: {url}, error: {err}"
        logger.error(msg)
        raise MilvusException(message=msg) from err
    if resp.status_code != 200:
        msg = f"Failed to post url: {url}, status code: {resp.status_code}"
        logger.error(msg)
        http_error = requests.HTTPError(msg, response=resp)
        raise MilvusException(message=msg) from http_error
    return resp


def _delete_request(
    url: str,
    api_key: str,
    timeout: int = 60,
    **kwargs,
) -> requests.Response:
    """Send a DELETE request

    Args:
        url (str): The endpoint URL
        api_key (str): API key for authentication
        timeout (int): Timeout for the request

    Returns:
        requests.Response: Response object.
    """
    try:
        resp = requests.delete(
            url=url,
            headers=_http_headers(api_key),
            timeout=timeout,
            **kwargs,
        )
        if resp.status_code != 200:
            _throw(f"Failed to delete url: {url}, status code: {resp.status_code}")
        else:
            return resp
    except Exception as err:
        _throw(f"Failed to delete url: {url}, error: {err}")

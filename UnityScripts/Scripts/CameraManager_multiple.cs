using UnityEngine;
using System;
using System.Threading;
using System.Collections;
using UnityEngine.EventSystems;
using UnityEngine.UI;
using System.Collections.Generic;
using System.IO;
using TMPro;
using DG.Tweening;
public class CameraManager_multiple : MonoBehaviour
{

    [SerializeField] private float panSpeed = 1.0f;
    [SerializeField] private float zoomSpeed = 10.0f;
    [SerializeField] private float rotateSpeedKeys = 4f;
    [SerializeField] private float rotateSpeedMouse = 4.0f;
    [SerializeField] private float draggingSpeed = 0.2f;
    [SerializeField] private float maxZoom = 25.0f;
    [SerializeField] private float minZoom = 150.0f;
    // Limits
    [SerializeField] float startFOV = 15;        //starting

    private bool isDragging;
    private Vector3 lastMousePosition;
    private Vector3 currentMousePosition;
    private float x;
    private float y;
    private float z;

    public Camera cam;
    public Camera cam2;
    public List<CarWalkPath> carpathlist = new List<CarWalkPath>();
    public List<GameObject> carpath_obj_list = new List<GameObject>();
    public List<float> carspeedlist = new List<float>();
    public CarWalkPath walkPath;
    public int num;
    public float camSpeed;
    public float camUnitAngle;
    public float actionTime;
    RenderTexture cameraView = null;
    public InputField camSpeedText;
    public InputField camUnitAngleText;
    public Dropdown carpath_select;
    public Dropdown carspeed_select;
    private float ScaleFactor;
    public GameObject visualizationPrefab;

    private void Start()
    {
        // cam = Camera.main;
        //cam.fieldOfView = startFOV;
        cameraView = new RenderTexture(Screen.width, Screen.height, 24);
        cameraView.enableRandomWrite = true;
        cam.targetTexture = cameraView;
        x = 0;
        y = 0;
        z = 0;
        actionTime = 2;
        ScaleFactor = 1f;
        startFOV = cam.fieldOfView;
    }

    private float GetScaleFactor(float fov)
    {
        float ret;
        ret = fov/startFOV;
        return ret;
    }

    private void Update()
    {
        currentMousePosition = Input.mousePosition;

        lastMousePosition = Input.mousePosition;
        // print(DOTween.IsTweening(transform));
        // AniNum = DOTween.TotalPlayingTweens();
        if(float.TryParse(camSpeedText.text,out float cs) && float.TryParse(camUnitAngleText.text,out float ca))
        {
            camSpeed = float.Parse(camSpeedText.text);
            camUnitAngle = float.Parse(camUnitAngleText.text);
        }
        else
        {
            camSpeed = 1;
            camUnitAngle = 5;
        }
        // Vector3 screenPosition = Input.mousePosition;
        // print(screenPosition);
    }


    public void ZoomIn()
    {
        //cam.fieldOfView = Mathf.Clamp(cam.fieldOfView - 10, minZoom, maxZoom);
        cam.DOFieldOfView(Mathf.Clamp(cam.fieldOfView - 5, 5, 80),1).SetEase(Ease.Linear);
        cam2.DOFieldOfView(Mathf.Clamp(cam2.fieldOfView - 5, 5, 80),1).SetEase(Ease.Linear);
    }

    public void ZoomOut()
    {
        //cam.fieldOfView = Mathf.Clamp(cam.fieldOfView + 10, minZoom, maxZoom);
        // cam.fieldOfView += 1;
        // cam2.fieldOfView += 1;
        cam.DOFieldOfView(Mathf.Clamp(cam.fieldOfView + 5, 5, 80),1).SetEase(Ease.Linear);
        cam2.DOFieldOfView(Mathf.Clamp(cam2.fieldOfView + 5, 5, 80),1).SetEase(Ease.Linear);
    }

    public void RightRotate()
    {
        // transform.Rotate(new Vector3(0, rotateSpeedKeys, 0));
        ScaleFactor = GetScaleFactor(cam.fieldOfView);
        y = Mathf.Clamp(y+camUnitAngle*ScaleFactor,-35,35); //-175_175
        transform.DOLocalRotate(new Vector3(x,y,z), camSpeed*ScaleFactor).SetEase(Ease.Linear);
    }

    public void LeftRotate()
    {
        //transform.Rotate(new Vector3(0, -rotateSpeedKeys, 0));
        ScaleFactor = GetScaleFactor(cam.fieldOfView);
        y = Mathf.Clamp(y-camUnitAngle*ScaleFactor,-35,35); //-175_175
        transform.DOLocalRotate(new Vector3(x,y,z), camSpeed*ScaleFactor).SetEase(Ease.Linear);
    }

    public void UpRotate()
    {
        // transform.Rotate(new Vector3(-rotateSpeedKeys, 0, 0));
        // Vector3 eulerAngles = transform.eulerAngles;
        // eulerAngles.x -= rotateSpeedKeys;
        // transform.eulerAngles = eulerAngles;
        ScaleFactor = GetScaleFactor(cam.fieldOfView);
        x = Mathf.Clamp(x-camUnitAngle*ScaleFactor,-15,15); //-35_35
        transform.DOLocalRotate(new Vector3(x,y,z), camSpeed*ScaleFactor).SetEase(Ease.Linear);
        
    }

    public void DownRotate()
    {
        // transform.Rotate(new Vector3(rotateSpeedKeys, 0, 0));
        // Vector3 eulerAngles = transform.eulerAngles;
        // eulerAngles.x += rotateSpeedKeys;
        // transform.eulerAngles = eulerAngles;
        ScaleFactor = GetScaleFactor(cam.fieldOfView);
        x = Mathf.Clamp(x+camUnitAngle*ScaleFactor,-15,15); //-35_35
        transform.DOLocalRotate(new Vector3(x,y,z), camSpeed*ScaleFactor).SetEase(Ease.Linear);
    }

    Texture2D screenShot = null;

    public void SendImage()
    {
        if (null == screenShot)
        {
            screenShot = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
        }

        // 读取屏幕像素进行渲染
        RenderTexture.active = cameraView;
        screenShot.ReadPixels(new Rect(0, 0, cameraView.width, cameraView.height), 0, 0);
        RenderTexture.active = null;
        byte[] bytes = screenShot.EncodeToJPG();
        File.WriteAllBytes(Application.dataPath + "/image/SavedScreen.jpg", bytes);
    }

    public void Capture()
    {
        if (null == screenShot)
        {
            screenShot = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
        }

        // 读取屏幕像素进行渲染
        RenderTexture.active = cameraView;
        screenShot.ReadPixels(new Rect(0, 0, cameraView.width, cameraView.height), 0, 0);
        RenderTexture.active = null;
        byte[] bytes = screenShot.EncodeToJPG();
        File.WriteAllBytes(Application.dataPath + "/dataset/image/"+ num.ToString() +".jpg", bytes);
        num++;
    }

    public void Reset()
    {
        cam.fieldOfView = startFOV;
        cam2.fieldOfView = startFOV;
        transform.eulerAngles = new Vector3 (0,0,0);
        x = 0;
        y = 0;
        z = 0;
        ScaleFactor = 1f;
        PopulateCar();
    }

    public void Delete_Obj(int x, int y)
    {
        Vector3 delete_obj_pos = new Vector3(x, 540-y, 0);
        // print(delete_obj_pos);
        Vector3 worldPosition = Camera.main.ScreenToWorldPoint(delete_obj_pos);
        // Debug.DrawRay(worldPosition, Vector3.forward, Color.red, 0.1f);

        Ray ray = Camera.main.ScreenPointToRay(delete_obj_pos);
        RaycastHit hit;
        if(Physics.Raycast(ray, out hit))
        {
            // // 在碰撞点处实例化可视化对象
            // GameObject visualization = Instantiate(visualizationPrefab, hit.point, Quaternion.identity);              
            // // 计算射线长度并设置可视化对象的缩放
            // float distance = Vector3.Distance(ray.origin, hit.point);
            // visualization.transform.localScale = new Vector3(0.1f, 0.1f, distance);
            // // 使可视化对象朝向射线方向
            // visualization.transform.LookAt(ray.origin);

            GameObject hitObject = hit.collider.gameObject;
            print(hitObject);
            if(hitObject.tag == "Car")
            {
                // Destroy(hitObject);
                hitObject.SetActive(false);
            }
        }
    }


    public void PopulateCar()
    {
        if (walkPath.par != null)
            {
                foreach (Transform item in walkPath.par.transform)
                {
                    if (item.GetComponent<AddTrailer>())
                    {
                        item.GetComponent<AddTrailer>().OnDestroy();
                    }
                }

                DestroyImmediate(walkPath.par);
            }

            if (walkPath.walkingPrefabs != null && walkPath.walkingPrefabs.Length > 0 && walkPath.walkingPrefabs[0] != null)
            {
                walkPath.SpawnPeople();
            }
    }

    public void CarPathSelect()
    {
        print(carpath_select.value);
        walkPath = carpathlist[carpath_select.value];
        for(int i =0; i<carpathlist.Count; i++)
        {
            if(i != carpath_select.value)
            {
                carpath_obj_list[i].SetActive(false);
            }
            else
            {
                carpath_obj_list[i].SetActive(true);
            }
        }
    }

    public void CarSpeedSelect()
    {
        walkPath.moveSpeed = carspeedlist[carspeed_select.value];
    }

}
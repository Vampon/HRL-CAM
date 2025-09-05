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
public class CameraManager : MonoBehaviour
{

    [SerializeField] private float panSpeed = 1.0f;
    [SerializeField] private float zoomSpeed = 10.0f;
    [SerializeField] private float rotateSpeedKeys = 4f;
    [SerializeField] private float rotateSpeedMouse = 4.0f;
    [SerializeField] private float draggingSpeed = 0.2f;
    [SerializeField] private float maxZoom = 25.0f;
    [SerializeField] private float minZoom = 150.0f;
    // Limits
    [SerializeField] float initFOV = 15;        //starting

    private bool isDragging;
    private Vector3 lastMousePosition;
    private Vector3 currentMousePosition;
    private float x;
    private float y;
    private float z;

    public string ID;
    public Camera cam;
    public Camera cam2;
    public GameManager gm;
    public bool isRunning;
    public bool isProcessing;
    public List<CarWalkPath> carpathlist = new List<CarWalkPath>();
    public List<GameObject> carpath_obj_list = new List<GameObject>();
    public List<float> carspeedlist = new List<float>();
    public CarWalkPath walkPath;
    public GameObject walkPath_2;
    public UdpSocket udpsocket;
    public SectorArea sectorArea;
    public int num;
    public int CarNum;
    public int carInViewNum = 0;
    public float camSpeed;
    public float camUnitAngle;
    public float actionTime;
    RenderTexture cameraView = null;
    public InputField camSpeedText;
    public InputField camUnitAngleText;
    public Dropdown carpath_select;
    public Dropdown carspeed_select;
    private float ScaleFactor;
    private float scalefactor;
    public bool UseSeed;
    public int SeedIdx;
    public int[] randomSeed = new int[400];
    public int[] staticSeed = new int[400];
    private Texture2D screenShot;
    private static GameObject[] carObjects; 
    private bool isZoomingOrRotating = false;

    private void Start()
    {
        // cam = Camera.main;
        // cam.fieldOfView = startFOV;
        isRunning = false;
        isProcessing = false;
        SeedIdx = 0;
        cameraView = new RenderTexture(Screen.width, Screen.height, 24);
        cameraView.enableRandomWrite = true;
        cam.targetTexture = cameraView;
        x = 0;
        y = 0;
        z = 0;
        actionTime = 2;
        ScaleFactor = 1f;
        scalefactor = 1f;
        initFOV = cam.fieldOfView;
        carInViewNum = 0;
        if(UseSeed)
        {
            UnityEngine.Random.InitState(56);
        }
        
        for(int i = 0; i < randomSeed.Length; i++)
        {
            randomSeed[i] = UnityEngine.Random.Range(1,10000);
        }

        for(int i = 0; i < staticSeed.Length; i++)
        {
            staticSeed[i] = -1;
        }

    }

    private float GetScaleFactor(float fov)
    {
        float ret;
        ret = fov/initFOV;
        return ret;
    }

    private void Update()
    {
        // currentMousePosition = Input.mousePosition;

        // lastMousePosition = Input.mousePosition;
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
        
        // print(CarNum);
        // Vector3 screenPosition = Input.mousePosition;
        // print(screenPosition);
        // findCameraViewObj();
    }

    
    public void ZoomIn(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(AdjustFieldOfView(-5 * actionTime, actionTime/scalefactor));
        // SetCameraView();
    }

    public void ZoomOut(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(AdjustFieldOfView(5 * actionTime, actionTime/scalefactor));
        // SetCameraView();
    }

    public void LeftRotate(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(RotateCamera(new Vector3(0, -camUnitAngle * actionTime, 0), actionTime/scalefactor));
    }

    public void RightRotate(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(RotateCamera(new Vector3(0, camUnitAngle * actionTime, 0), actionTime/scalefactor));
    }

    public void UpRotate(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(RotateCamera(new Vector3(-camUnitAngle * actionTime, 0, 0), actionTime/scalefactor));
    }

    public void DownRotate(float actionTime)
    {
        if (isRunning || isZoomingOrRotating) return;
        isRunning = true;
        isZoomingOrRotating = true;
        StartCoroutine(RotateCamera(new Vector3(camUnitAngle * actionTime, 0, 0), actionTime/scalefactor));
    }

    private IEnumerator AdjustFieldOfView(float fovChange, float duration)
    {
        float startFOV = cam.fieldOfView;
        float targetFOV = Mathf.Clamp(startFOV + fovChange, 5, 80);
        float elapsed = 0f;

        while (elapsed < duration)
        {
            cam.fieldOfView = Mathf.Lerp(startFOV, targetFOV, elapsed / duration);
            cam2.fieldOfView = Mathf.Lerp(startFOV, targetFOV, elapsed / duration);
            elapsed += Time.fixedDeltaTime;
            yield return null;
        }

        cam.fieldOfView = targetFOV;
        cam2.fieldOfView = targetFOV;
        OnActionComplete();
    }

    private IEnumerator RotateCamera(Vector3 rotationChange, float duration)
    {
        Vector3 startRotation = new Vector3(x,y,z);
        x = Mathf.Clamp(x+rotationChange.x,-20,20);
        y = Mathf.Clamp(y+rotationChange.y,-50,50);
        Vector3 targetRotation = new Vector3(x,y,z);
        float elapsed = 0f;

        while (elapsed < duration)
        {
            transform.localEulerAngles = Vector3.Lerp(startRotation, targetRotation, elapsed / duration);
            elapsed += Time.fixedDeltaTime;
            yield return null;
        }

        transform.localEulerAngles = targetRotation;
        OnActionComplete();
    }

    public void Stay(float actionTime)
    {
        // Do nothing but call OnActionComplete after the duration
        StartCoroutine(StayCoroutine(actionTime/ scalefactor));
    }

    private IEnumerator StayCoroutine(float actionTime)
    {
        yield return new WaitForSeconds(actionTime);
        OnActionComplete();
    }

    private IEnumerator ResetFieldOfView(float targetFOV, float duration)
    {
        float startFOV = cam.fieldOfView;
        float elapsed = 0f;

        while (elapsed < duration)
        {
            cam.fieldOfView = Mathf.Lerp(startFOV, targetFOV, elapsed / duration);
            cam2.fieldOfView = Mathf.Lerp(startFOV, targetFOV, elapsed / duration);
            elapsed += Time.fixedDeltaTime;
            yield return null;
        }

        cam.fieldOfView = targetFOV;
        cam2.fieldOfView = targetFOV;
        OnActionComplete();
    }

    private IEnumerator ResetRotateCamera(Vector3 startRotation, Vector3 targetRotation, float duration)
    {
        float elapsed = 0f;

        while (elapsed < duration)
        {
            transform.localEulerAngles = Vector3.Lerp(startRotation, targetRotation, elapsed / duration);
            elapsed += Time.fixedDeltaTime;
            yield return null;
        }
        transform.localEulerAngles = targetRotation;
        OnActionComplete();
    }
    
    

    public void Reset()
    {
        Vector3 startRotation = new Vector3(x,y,z);
        x = 0;
        y = 0;
        z = 0;
        Vector3 targetRotation = new Vector3(x,y,z);
        StartCoroutine(ResetRotateCamera(startRotation, targetRotation, actionTime/scalefactor));
        StartCoroutine(ResetFieldOfView(initFOV, actionTime/scalefactor));
        carObjects = null;
        switch (carpath_select.value)
        {
            case 8:
                CarPathLevel_1();
                break;
            default:
                break;
        }
        PopulateCar();
    }

    public void OnActionComplete()
    {
        udpsocket.WaitForAction(this.ID);
        isRunning = false;
        isZoomingOrRotating = false;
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
                SeedIdx += 1;
                // float biasedMoveSpeedValue = BiasedRandomNumber(0.6f);
                // walkPath.moveSpeed = biasedMoveSpeedValue;
            }
    }
    
    public void CarPathSelect()
    {

        for(int i=0; i<carpathlist.Count; i++)
        {
            if(i != carpath_select.value)
            {
                if(i < 8)
                {
                    carpath_obj_list[i].SetActive(false);
                }
            }
            else
            {
                carpath_obj_list[i].SetActive(true);
                switch (i)
                {
                    case 8:
                        CarPathLevel_1();
                        break;
                    default:
                        break;
                }
            }
        }
    }
    
    public void CarPathLevel_1()// use for train
    {
        walkPath.Density = UnityEngine.Random.Range(0.028f,0.047f);
        if(UseSeed)
        {
            walkPath.seed = randomSeed[SeedIdx];
        }
        PopulateCar();
    }


    // Texture2D screenShot = null;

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
        File.WriteAllBytes(Application.dataPath + "/image/" + ID + "_SavedScreen.jpg", bytes);
    }

    public string SendImageAsBase64()
    {
        if (screenShot == null)
        {
            screenShot = new Texture2D(Screen.width, Screen.height, TextureFormat.RGB24, false);
        }

        RenderTexture.active = cameraView;
        screenShot.ReadPixels(new Rect(0, 0, cameraView.width, cameraView.height), 0, 0);
        RenderTexture.active = null;

        byte[] bytes = screenShot.EncodeToJPG();
        return System.Convert.ToBase64String(bytes);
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



    public void SetCameraView(){
        float aspectRatio = (float)Screen.width / Screen.height;
        float fieldOfView = cam2.fieldOfView;
        float horizontalFOV = 2*Mathf.Atan(Mathf.Tan(fieldOfView*Mathf.Deg2Rad/2)*aspectRatio)*Mathf.Rad2Deg;
        sectorArea.Refresh(sectorArea._radius, horizontalFOV, sectorArea._viewColor);
    }

    public void resetCarObjectsInViewStatus(){
        string targetTag = "Car"; 
        if (carObjects == null || carObjects.Length == 0) 
        {
            carObjects = GameObject.FindGameObjectsWithTag(targetTag);
        }
        foreach(GameObject obj in carObjects){
            if(obj.name.Contains("Car")){
                obj.GetComponent<ObjTag>().isInView = false;
            }
            
        }
    }



    public void findCameraViewObj(){
        carInViewNum = 0;
        string targetTag = "Car"; 
        if (carObjects == null || carObjects.Length == 0)
        {
            carObjects = GameObject.FindGameObjectsWithTag(targetTag);
        }

        foreach(GameObject obj in carObjects){
            Vector3 viewportPos = cam2.WorldToViewportPoint(obj.transform.position);
            // 判断物体是否在视野内
            if(viewportPos.z > 0 && viewportPos.x >= 0 && viewportPos.x <= 1 && viewportPos.y >= 0 && viewportPos.y <= 1 && obj.name.Contains(targetTag)){
                //Debug.Log(obj.name ); // + "_" + viewportPos
                if(obj.name.Contains("Car")){
                    obj.GetComponent<ObjTag>().isInView = obj.GetComponent<ObjTag>().isInView || true;
                }
            }else {
                if(obj.name.Contains("Car")){
                    obj.GetComponent<ObjTag>().isInView = obj.GetComponent<ObjTag>().isInView || false;
                }
            }
        }
    }

    // public void findCameraViewObj(){
    //     string targetTag = "Car";  // 目标Tag
    //     GameObject[] objs = GameObject.FindGameObjectsWithTag(targetTag);
    //     // 获取相机的视锥体平面
    //     Plane[] planes = GeometryUtility.CalculateFrustumPlanes(cam2);
    //     foreach(GameObject obj in objs){
    //         Renderer renderer = obj.GetComponentInChildren<Renderer>();
    //         if(renderer != null){
    //             Debug.Log("exist");
    //             if(GeometryUtility.TestPlanesAABB(planes,renderer.bounds)){
    //                 Debug.Log(obj.name);
    //             }
    //         }
    //     }
    // }

    // public void findCameraViewObj(){
    //     string targetTag = "Car";  // 目标Tag
    //     GameObject[] objs = GameObject.FindGameObjectsWithTag(targetTag);
    //     // 获取相机的FOV数值
    //     float fov = cam2.fieldOfView;

    //     // 获取相机的位置和朝向
    //     Vector3 cameraPosition = cam2.transform.position;
    //     Vector3 cameraForward = cam2.transform.forward;
    //     foreach(GameObject obj in objs){
    //         // 获取对象的位置
    //         Vector3 objectPosition = obj.transform.position;

    //         // 计算相机与对象之间的角度差
    //         Vector3 objectDirection = (objectPosition - cameraPosition).normalized;
    //         float angleDifference = Vector3.Angle(objectDirection, cameraForward);

    //         // 将垂直FOV转换为水平FOV
    //         float aspectRatio = cam2.aspect;
    //         float horizontalFOV = fov * aspectRatio;

    //         // 比较角度差与水平FOV的一半
    //         if (angleDifference <= horizontalFOV / 2)
    //         {
    //             // 对象在FOV内
    //             Debug.Log(obj.name + "对象在FOV内");
    //         }
    //         else
    //         {
    //             // 对象不在FOV内
    //             Debug.Log("对象不在FOV内");
    //         }
    //     }
    // }

    




}

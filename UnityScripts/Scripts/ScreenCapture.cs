using System;
using System.Collections.Generic;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine;
using System.IO;

public class ScreenCapture : MonoBehaviour
{

    public Camera cam;

    RenderTexture cameraView = null;


    void Start()
    {
        cameraView = new RenderTexture(Screen.width, Screen.height, 24);
        cameraView.enableRandomWrite = true;
        cam.targetTexture = cameraView;
    }



    void Update()
    {
       
    }

    void OnGUI()
    {
        GUI.DrawTexture(new Rect(10, 10, 240, 135), cameraView, ScaleMode.StretchToFill);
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
}
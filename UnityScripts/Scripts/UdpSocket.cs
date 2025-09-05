/*
Created by Youssef Elashry to allow two-way communication between Python3 and Unity to send and receive strings

Feel free to use this in your individual or commercial projects BUT make sure to reference me as: Two-way communication between Python 3 and Unity (C#) - Y. T. Elashry
It would be appreciated if you send me how you have used this in your projects (e.g. Machine Learning) at youssef.elashry@gmail.com

Use at your own risk
Use under the Apache License 2.0

Modified by: 
Youssef Elashry 12/2020 (replaced obsolete functions and improved further - works with Python as well)
Based on older work by Sandra Fang 2016 - Unity3D to MATLAB UDP communication - [url]http://msdn.microsoft.com/de-de/library/bb979228.aspx#ID0E3BAC[/url]
*/

using UnityEngine;
using System.Collections;
using System;
using System.Text;
using System.Net;
using System.Net.Sockets;
using System.Threading;
using UnityEngine.UI;
using TMPro;
using DG.Tweening;
using System.IO;
using System.Collections.Generic;
using Newtonsoft.Json;

[System.Serializable]
public class RtnInfo
{
    public string actionstate;
    public int carNum;
    public float moveSpeed;
    public int EnvSeed;
}

[System.Serializable]
public class CameraInfo
{
    public int status;
    public String action_type;
    public float action_time;
    public int  iteration_counter;
    public int end_iteration;
    public int uuid;

}

// 创建一个包装类来解析这个包装后的JSON
[System.Serializable]
public class Cameras
{
    public CameraInfo cam1;
    public CameraInfo cam2;
    public CameraInfo cam3;
}

public class UdpSocket : MonoBehaviour
{
    [HideInInspector] public bool isTxStarted = false;

    [SerializeField] string IP = "127.0.0.1"; 
    [SerializeField] int rxPort = 8005; 
    [SerializeField] int txPort = 8006; 

    int i = 0; 
    // Create necessary UdpClient objects
    UdpClient client;
    IPEndPoint remoteEndPoint;
    Thread receiveThread; // Receiving Thread
    public volatile bool action_done; 
    private float waitTime;
    public GameObject[] cameras;
    public GameObject gamemanager;
    public string action;
    public float actionTime;
    public Cameras camerasInfo;
    public MultiCameraManager multiCameraManager;
    public TextMeshProUGUI ACTION;
    public TextMeshProUGUI DONE;
    public InputField ip;
    public InputField rxport;
    public InputField txport;
    private object lockKey = new object();
    public int signal = 0;
    public Dictionary<string, bool> cameraActionDone = new Dictionary<string, bool>();
    public int epoch = -1;
    public int iteration = 0;


    private void Update()
    {

        if (AreAllCamerasDone()&&signal==0)
        {
            print("AreAllCamerasDone");
            // SaveTopViewImage();
            signal = 1;
            SendDataFromUnityToPython();
            ResetCameraActionDone();
            action_done = false;
            signal = 0;

        }
    }


    

    private void SendDataFromUnityToPython()
    {

        List<string> completeCam = new List<string>();
        foreach (GameObject c in cameras)
        {
            if (!c.GetComponent<CameraManager>().isRunning)
            {
                completeCam.Add(c.GetComponent<CameraManager>().ID);
                c.GetComponent<CameraManager>().SendImage();
            }
        }

        string message = "ActionDone" + "|" + multiCameraManager.CarNum + "&" + multiCameraManager.coverageRate + "%" + string.Join(", ", completeCam);
        SendData(message);
    }

        

    public void SendData(string message) // Use to send data to Python
    {
        try
        {
            byte[] data = Encoding.UTF8.GetBytes(message);
            client.Send(data, data.Length, remoteEndPoint);
            // print(message + "signal sent");
        }
        catch (Exception err)
        {
            print(err.ToString());
        }
    }

    public void SendDataByChunks(string message)
    {
        try
        {
            byte[] data = Encoding.UTF8.GetBytes(message);
            int maxPacketSize = 60000; 

            int totalPackets = (data.Length + maxPacketSize - 1) / maxPacketSize;

            for (int i = 0; i < totalPackets; i++)
            {
                int offset = i * maxPacketSize;
                int packetSize = Mathf.Min(maxPacketSize, data.Length - offset);
                byte[] packet = new byte[packetSize + 8]; 
                
                packet[0] = (byte)(totalPackets >> 24);
                packet[1] = (byte)(totalPackets >> 16);
                packet[2] = (byte)(totalPackets >> 8);
                packet[3] = (byte)(totalPackets);

                packet[4] = (byte)(i >> 24);
                packet[5] = (byte)(i >> 16);
                packet[6] = (byte)(i >> 8);
                packet[7] = (byte)(i);

                Array.Copy(data, offset, packet, 8, packetSize);

                client.Send(packet, packet.Length, remoteEndPoint);
            }
        }
        catch (Exception err)
        {
            print(err.ToString());
        }
    }


    void Awake()
    {
        action_done = false;
        lockKey = false;
        if(ip.text == "" || rxport.text == "" || txport.text == "" )
        {
            IP = "127.0.0.1"; 
            rxPort = 8005; 
            txPort = 8006; 
        }
        else
        {
            IP = ip.text;
            rxPort = int.Parse(rxport.text);
            txPort = int.Parse(txport.text);
        }

    
    }

    public void connect()
    {
        print("ip="+IP+",rxport="+rxPort.ToString()+",txport="+txPort.ToString());
        remoteEndPoint = new IPEndPoint(IPAddress.Parse(IP), txPort);

        client = new UdpClient(rxPort);

        receiveThread = new Thread(new ThreadStart(ReceiveData));
        // StartCoroutine(ReceiveDataCoroutine());
        receiveThread.IsBackground = true;
        receiveThread.Start();

        // Initialize (seen in comments window)
        print("UDP Comms Initialised");

    }

    private bool AreAllCamerasDone()
    {
        foreach (var camera in cameras)
        {
            var camManager = camera.GetComponent<CameraManager>();
            if (!cameraActionDone.ContainsKey(camManager.ID) || !cameraActionDone[camManager.ID])
            {
                return false;
            }
        }
        action_done = true;
        return true;
    }

    private void ResetCameraActionDone()
    {
        foreach (var camera in cameras)
        {
            var camManager = camera.GetComponent<CameraManager>();
            cameraActionDone[camManager.ID] = false;
        }
    }


    public float ParseRecvData(string data)
    {
        float parseValue;
        if(float.TryParse(data, out parseValue))
        {
            Debug.Log("解析浮点数");
        }
        else
        {
            Debug.Log("无法解析浮点数");
        }
        return parseValue;
    }

    // Receive data, update packets received
    private void ReceiveData()
    {
        while (true)
        {
            if(!action_done)
            {
                try
                {
                    IPEndPoint anyIP = new IPEndPoint(IPAddress.Any, 0);
                    byte[] data = client.Receive(ref anyIP);
                    string recvData = Encoding.UTF8.GetString(data);
                    camerasInfo = JsonUtility.FromJson<Cameras>(recvData);
                    // signal = 0;

                    iteration += 1;
                    Loom.QueueOnMainThread((param) =>
                    {
                        if(camerasInfo.cam1.status==0){
                            CameraManager cm = getInstance("cam1");
                            execute_action(camerasInfo.cam1.action_type, camerasInfo.cam1.action_time, cm);
                        }
                        if(camerasInfo.cam2.status==0){
                            CameraManager cm = getInstance("cam2");
                            execute_action(camerasInfo.cam2.action_type, camerasInfo.cam2.action_time, cm);
                        }
                        if(camerasInfo.cam3.status==0){
                            CameraManager cm = getInstance("cam3");
                            execute_action(camerasInfo.cam3.action_type, camerasInfo.cam3.action_time, cm);
                        }
                        bool firstTag = true;
                        foreach(GameObject c in cameras){
                            if(firstTag){
                                c.GetComponent<CameraManager>().resetCarObjectsInViewStatus();
                                firstTag = false;
                            }
                            c.GetComponent<CameraManager>().findCameraViewObj();
                        }
                        
                    }, null);
                    // Thread.Sleep(100);
                    // StartCoroutine(CallGetComponent());
                }
                catch (Exception err)
                {
                    print(err.ToString());
                }
            }
            
        }
    }


    private void ProcessInput(string input)
    {
        // PROCESS INPUT RECEIVED STRING HERE

        if (!isTxStarted) // First data arrived so tx started
        {
            isTxStarted = true;
        }
    }

    //Prevent crashes - close clients and threads properly!
    void OnDisable()
    {
        if (receiveThread != null)
            receiveThread.Abort();

        client.Close();
    }

    IEnumerator CallGetComponent()
    {
        
        while(true){
            yield return new WaitForSeconds(0.1f);
            if(camerasInfo.cam1.status==0){
            CameraManager cm = getInstance("cam1");
            execute_action(camerasInfo.cam1.action_type, camerasInfo.cam1.action_time, cm);
            }
            if(camerasInfo.cam2.status==0){
                CameraManager cm = getInstance("cam2");
                execute_action(camerasInfo.cam1.action_type, camerasInfo.cam1.action_time, cm);
            }
            if(camerasInfo.cam3.status==0){
                CameraManager cm = getInstance("cam3");
                execute_action(camerasInfo.cam1.action_type, camerasInfo.cam1.action_time, cm);
            }
        }
        
    }

    CameraManager getInstance(String id){
        if(id=="cam1"){
            return cameras[1].GetComponent<CameraManager>();
        }else if(id=="cam2"){
            return cameras[2].GetComponent<CameraManager>();
        }else if(id=="cam3"){
            return cameras[0].GetComponent<CameraManager>();
        }else{
            return null;
        }
    }

    void execute_action(string action, float actionTime, CameraManager cm)
    {
        if (action == "RIGHT")
        {
            cm.RightRotate(actionTime);
        }
        else if (action == "LEFT")
        {
            cm.LeftRotate(actionTime);
        }
        else if (action == "UP")
        {
            cm.UpRotate(actionTime);
        }
        else if (action == "DOWN")
        {
            cm.DownRotate(actionTime);
        }
        else if (action == "ZOOMIN")
        {
            cm.ZoomIn(actionTime);
        }
        else if (action == "ZOOMOUT")
        {
            cm.ZoomOut(actionTime);
        }
        else if (action == "RESET")
        {
            epoch += 1;
            iteration = 0;
            cm.Reset();
        }
        else if (action == "STAY")
        {
            cm.Stay(actionTime);
        }
    }
    

    public void WaitForAction(String id)
    {
        cameraActionDone[id] = true;
        return;
    }
    
}

using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;
using TMPro;
using DG.Tweening;

public class MultiCameraManager : MonoBehaviour
{
    public CameraManager camManager1;
    public CameraManager camManager2;
    public CameraManager camManager3;

    public GameManager gm;
    public List<CarWalkPath> carpathlist = new List<CarWalkPath>();
    public List<GameObject> carpath_obj_list = new List<GameObject>();
    public List<float> carspeedlist = new List<float>();
    public CarWalkPath walkPath;
    public GameObject walkPath_2;
    public int CarNum;
    public int CarInViewNum;
    public float coverageRate;
    public Dropdown carpath_select;
    public Dropdown carspeed_select;
    public bool UseSeed;
    public int SeedIdx;
    public int[] randomSeed = new int[400];
    public int[] staticSeed = new int[400];

    // Start is called before the first frame update
    void Start()
    {
        Transform WOtrans = carpath_obj_list[carpath_select.value].transform.Find("walkingObjects");
        CarNum = WOtrans.childCount;
        CarInViewNum = 0;
        for (int i = 0; i < CarNum; i++) // 遍历所有子对象
        {
            Transform obj = WOtrans.GetChild(i); // 获取子对象的Transform
            GameObject childObject = obj.gameObject; // 获取子对象的GameObject
            if (childObject != null)
            {
                // 获取并使用子对象的ObjTag属性
                if(obj.GetComponent<ObjTag>().isInView){
                    CarInViewNum++;
                }
            }
        }
        SeedIdx = 0;
        if(UseSeed)
        {
            UnityEngine.Random.InitState(3407);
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

    // Update is called once per frame
    void Update()
    {
        Transform WOtrans = carpath_obj_list[0].transform.Find("walkingObjects");
        CarNum = WOtrans.childCount;
        CarInViewNum = 0;
        for (int i = 0; i < CarNum; i++) // 遍历所有子对象
        {
            Transform obj = WOtrans.GetChild(i); // 获取子对象的Transform
            GameObject childObject = obj.gameObject; // 获取子对象的GameObject
            // 获取并使用子对象的ObjTag属性
            if(childObject.GetComponent<ObjTag>().isInView){
                CarInViewNum++;
            }
        }
        // Debug.Log("coverage rate:" + (CarInViewNum).ToString() + "/" + (CarNum).ToString());
        coverageRate = (float)CarInViewNum/(float)CarNum;
    }

    public void Reset(){
        switch (carpath_select.value)
        {
            case 8:
                CarPathLevel_1();
                break;
            case 9:
                CarPathLevel_2();
                break;
            case 10:
                CarPathLevel_3();
                break;
            default:
                break;
        }
        PopulateCar();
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
            }
    }

    public void CarPathSelect()
    {

        walkPath = carpathlist[carpath_select.value];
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
                    case 9:
                        CarPathLevel_2();
                        break;
                    case 10:
                        CarPathLevel_3();
                        break;
                    default:
                        break;
                }
            }
        }
    }

    public void CarSpeedSelect()
    {
        walkPath.moveSpeed = carspeedlist[carspeed_select.value];
    }


    public void CarPathLevel_1()// use for train
    {
        float biasedMoveSpeedValue = BiasedRandomNumber_for_train(1f);  //0.65f
        walkPath.moveSpeed = biasedMoveSpeedValue;
        walkPath.Density = 0.015f;
        PopulateCar();
    }

    public void CarPathLevel_2() // use for experiment
    {
        float biasedMoveSpeedValue = BiasedRandomNumber(0.6f);
        walkPath.moveSpeed = biasedMoveSpeedValue;
        walkPath.Density = 0.015f;
        float t = UnityEngine.Random.Range(0.4f,0.65f);
        gm.TimeSlider.value = t;
        if(UseSeed)
        {
            walkPath.seed = randomSeed[SeedIdx];
        }
        else
        {
            walkPath.seed = staticSeed[SeedIdx];
        }
        
        // PopulateCar();
    }

    public void CarPathLevel_3() // use for mutiple_experiment
    {
        float biasedMoveSpeedValue = BiasedRandomNumber_2(0.6f);
        walkPath.moveSpeed = biasedMoveSpeedValue;
        float density_1 = UnityEngine.Random.Range(0.015f,0.065f);
        walkPath.Density = density_1;//0.015f;
        if(UseSeed)
        {
            walkPath.seed = randomSeed[SeedIdx];
        }
        else
        {
            walkPath.seed = staticSeed[SeedIdx];
        }
        // PopulateCar();
    }

    float BiasedRandomNumber_for_train(float biasFactor)
    {
        float randomNumber = UnityEngine.Random.Range(0f, 1f);
        
        if (randomNumber <= biasFactor)
        {
            return 0f; 
        }
        else
        {
            return UnityEngine.Random.Range(1f, 2f); 
        }
    }

    float BiasedRandomNumber(float biasFactor)
    {
        if(UseSeed)
        {
            UnityEngine.Random.InitState(walkPath.seed);
        }
        float randomNumber = UnityEngine.Random.Range(0f, 1f);
        
        if (randomNumber <= biasFactor)
        {
            return 0f; // Return 0 with biasFactor probability
        }
        else if (randomNumber <= 0.8f && randomNumber > 0.6f)
        {
            return UnityEngine.Random.Range(1f, 4f); 
        }
        else if (randomNumber <= 0.9f && randomNumber > 0.8f)
        {
            return UnityEngine.Random.Range(4f, 8f); 
        }
        else if (randomNumber <= 0.95f && randomNumber > 0.9f)
        {
            return UnityEngine.Random.Range(8f, 12f); 
        }
        else if (randomNumber <= 0.98f && randomNumber > 0.95f)
        {
            return UnityEngine.Random.Range(12f, 16f); 
        }
        else
        {
            return UnityEngine.Random.Range(16f, 20f); 
        }
    }

    float BiasedRandomNumber_2(float biasFactor)
    {
        float randomNumber = UnityEngine.Random.Range(0f, 1f);
        
        if (randomNumber <= biasFactor)
        {
            return 0f; // Return 0 with biasFactor probability
        }
        else if (randomNumber <= 0.8f && randomNumber > 0.6f)
        {
            return UnityEngine.Random.Range(1f, 4f); 
        }
        else if (randomNumber <= 0.9f && randomNumber > 0.8f)
        {
            return UnityEngine.Random.Range(4f, 8f); 
        }
        else if (randomNumber <= 0.95f && randomNumber > 0.9f)
        {
            return UnityEngine.Random.Range(8f, 12f); 
        }
        else if (randomNumber <= 0.98f && randomNumber > 0.95f)
        {
            return UnityEngine.Random.Range(12f, 16f); 
        }
        else
        {
            return UnityEngine.Random.Range(16f, 20f);
        }
    }
}

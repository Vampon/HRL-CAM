using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public class GameManager : MonoBehaviour
{
    public Slider TimeSlider;
    public Slider TimeSpeed;
    public Text TimeSpeedText;
    // Start is called before the first frame update
    void Start()
    {
        TimeSpeed.value = 0.4f;
    }

    // Update is called once per frame
    void Update()
    {
        if(TimeSlider.value > 0.65f)
        {
            TimeSlider.value = 0.4f;
        }
        
        if(TimeSpeed.value >= 0f && TimeSpeed.value < 0.25f)
        {
            TimeSpeed.value = 0f;
            Time.timeScale = 0.5f;
            TimeSpeedText.text = "0.5x";
        }
        else if(TimeSpeed.value >= 0.25f && TimeSpeed.value < 0.5f)
        {
            TimeSpeed.value = 0.25f;
            Time.timeScale = 1;
            TimeSpeedText.text = "1x";
        }
        else if(TimeSpeed.value >= 0.5f && TimeSpeed.value < 0.75f)
        {
            TimeSpeed.value = 0.5f;
            Time.timeScale = 2;
            TimeSpeedText.text = "2x";
        }
        else if(TimeSpeed.value >= 0.75f && TimeSpeed.value < 1f)
        {
            TimeSpeed.value = 0.75f;
            Time.timeScale = 3;
            TimeSpeedText.text = "3x";
        }
        else if(TimeSpeed.value == 1f)
        {
            TimeSpeed.value = 1f;
            Time.timeScale = 4;
            TimeSpeedText.text = "4x";
        }
        
    }

    public void reset()
    {
        SceneManager.LoadScene(0);
    }
}

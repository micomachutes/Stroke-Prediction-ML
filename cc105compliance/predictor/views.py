from django.shortcuts import render, redirect
from django.contrib.auth.forms import UserCreationForm
from django.contrib.auth.decorators import login_required
from django.contrib import messages
import pandas as pd
import pickle
import os
import json
from django.contrib.auth import logout

def home(request):
    if request.user.is_authenticated:
        messages.success(request, f'Welcome back, {request.user.username}!')
    return render(request, 'predictor/home.html')

def register(request):
    if request.method == 'POST':
        form = UserCreationForm(request.POST)
        if form.is_valid():
            form.save()
            messages.success(request, 'Account created successfully! Please log in.')
            return redirect('login')
    else:
        form = UserCreationForm()
    return render(request, 'predictor/register.html', {'form': form})

@login_required
def predict(request):
    if request.method == 'POST':
        try:
            # Load the model and label encoders
            model_path = os.path.join(os.path.dirname(__file__), '..', 'stroke_prediction_model.pkl')
            encoders_path = os.path.join(os.path.dirname(__file__), '..', 'label_encoders.pkl')
            
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            with open(encoders_path, 'rb') as f:
                encoders = pickle.load(f)
            
            # Get form data
            input_data = {
                'gender': request.POST['gender'],
                'age': float(request.POST['age']),
                'hypertension': int(request.POST['hypertension']),
                'heart_disease': int(request.POST['heart_disease']),
                'ever_married': request.POST['ever_married'],
                'work_type': request.POST['work_type'],
                'Residence_type': request.POST['residence_type'],
                'avg_glucose_level': float(request.POST['avg_glucose_level']),
                'bmi': float(request.POST['bmi']),
                'smoking_status': request.POST['smoking_status']
            }
            
            # Create DataFrame from input
            df = pd.DataFrame([input_data])
            
            # Encode categorical variables
            categorical_columns = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']
            for column in categorical_columns:
                df[column] = encoders[column].transform(df[column])
            
            # Make prediction
            prediction = model.predict(df)
            prediction_result = 'High risk of stroke' if prediction[0] == 1 else 'Low risk of stroke'
            
            # Store prediction results in session
            request.session['prediction_result'] = prediction_result
            request.session['input_data'] = input_data
            
            # Redirect to result page
            return redirect('predictor:result')
            
        except Exception as e:
            messages.error(request, f'Error making prediction: {str(e)}')
    
    return render(request, 'predictor/predict.html')

@login_required
def result(request):
    if not request.session.get('prediction_result'):
        return redirect('predictor:predict')
    return render(request, 'predictor/result.html', {
        'prediction_result': request.session.get('prediction_result'),
        'input_data': request.session.get('input_data')
    })

@login_required
def dashboard(request):
    try:
        # Load the dataset
        df = pd.read_csv(os.path.join(os.path.dirname(__file__), '..', 'healthcare-dataset-stroke-data.csv'))
        
        # Calculate statistics
        total_records = len(df)
        stroke_cases = df['stroke'].sum()
        stroke_percentage = (stroke_cases / total_records) * 100
        
        # Age distribution
        age_stats = df['age'].describe()
        age_stats_dict = {
            'min': round(age_stats['min'], 2),
            'mean': round(age_stats['mean'], 2),
            'max': round(age_stats['max'], 2)
        }
        
        # Gender distribution
        gender_dist = df['gender'].value_counts().to_dict()
        
        # Risk factors
        hypertension_cases = df['hypertension'].sum()
        heart_disease_cases = df['heart_disease'].sum()
        
        context = {
            'total_records': total_records,
            'stroke_cases': stroke_cases,
            'stroke_percentage': round(stroke_percentage, 2),
            'age_stats': json.dumps(age_stats_dict),
            'gender_dist': json.dumps(gender_dist),
            'hypertension_cases': hypertension_cases,
            'heart_disease_cases': heart_disease_cases
        }
        
    except Exception as e:
        messages.error(request, f'Error loading dashboard data: {str(e)}')
        context = {}
    
    return render(request, 'predictor/dashboard.html', context)


def logout_view(request):
    logout(request)
    messages.success(request, 'You have been successfully logged out.')
    return redirect('predictor:home')

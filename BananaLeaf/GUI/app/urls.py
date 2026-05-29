from django.urls import path
from . import views

urlpatterns = [

    path('', views.login_page, name='login'),

    path('register/', views.register_page, name='register'),

    path('home/', views.home, name='home'),

    path('logout/', views.logout_page, name='logout'),
]